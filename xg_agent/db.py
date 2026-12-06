"""SQLite persistence layer for the 24/7 xG Value Agent."""

import os
import sqlite3
import datetime

DB_PATH = os.environ.get("XG_DB_PATH", os.path.join(os.path.dirname(__file__), "data", "xg_agent.db"))


def get_conn() -> sqlite3.Connection:
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    return conn


def init_db():
    with get_conn() as conn:
        conn.executescript("""
        CREATE TABLE IF NOT EXISTS picks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            match_date TEXT NOT NULL,
            kickoff TEXT NOT NULL,
            league TEXT NOT NULL,
            home TEXT NOT NULL,
            away TEXT NOT NULL,
            match_url TEXT DEFAULT '',
            market TEXT NOT NULL,
            selection TEXT NOT NULL,
            h_xg REAL NOT NULL,
            a_xg REAL NOT NULL,
            cal_prob REAL NOT NULL,
            min_odds REAL NOT NULL,
            live_odds REAL,
            ev REAL,
            tier TEXT NOT NULL DEFAULT 'WATCH',
            status TEXT NOT NULL DEFAULT 'PENDING',
            ft_score TEXT DEFAULT '',
            ht_score TEXT DEFAULT '',
            pnl REAL DEFAULT 0.0,
            created_at TEXT NOT NULL,
            settled_at TEXT DEFAULT '',
            UNIQUE(match_date, home, away, market)
        );

        CREATE TABLE IF NOT EXISTS settled_matches (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            match_date TEXT NOT NULL,
            league TEXT NOT NULL,
            home TEXT NOT NULL,
            away TEXT NOT NULL,
            h_xg REAL NOT NULL,
            a_xg REAL NOT NULL,
            hg INTEGER NOT NULL,
            ag INTEGER NOT NULL,
            ht_h INTEGER,
            ht_a INTEGER,
            recorded_at TEXT NOT NULL,
            UNIQUE(match_date, home, away)
        );

        CREATE TABLE IF NOT EXISTS runs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_type TEXT NOT NULL,
            started_at TEXT NOT NULL,
            finished_at TEXT NOT NULL,
            summary TEXT NOT NULL,
            ok INTEGER NOT NULL DEFAULT 1
        );
        """)


def upsert_pick(pick: dict) -> bool:
    """Insert or update a pending pick, deduplicating ±1 day for the same (home, away, market)."""
    now = datetime.datetime.utcnow().isoformat(timespec="seconds") + "Z"
    dt = datetime.date.fromisoformat(pick["match_date"])
    d_prev = (dt - datetime.timedelta(days=1)).isoformat()
    d_next = (dt + datetime.timedelta(days=1)).isoformat()
    with get_conn() as conn:
        existing = conn.execute(
            """SELECT id, status, live_odds FROM picks
               WHERE home=? AND away=? AND market=?
                 AND match_date IN (?, ?, ?)
               ORDER BY id ASC LIMIT 1""",
            (pick["home"], pick["away"], pick["market"], d_prev, pick["match_date"], d_next),
        ).fetchone()
        if existing:
            if existing["status"] == "PENDING":
                conn.execute(
                    """UPDATE picks
                       SET kickoff=?, match_url=?, h_xg=?, a_xg=?, cal_prob=?, min_odds=?,
                           live_odds=COALESCE(?, live_odds), ev=COALESCE(?, ev), tier=?
                       WHERE id=?""",
                    (
                        pick["kickoff"], pick.get("match_url", ""),
                        pick["h_xg"], pick["a_xg"], pick["cal_prob"], pick["min_odds"],
                        pick.get("live_odds"), pick.get("ev"), pick["tier"], existing["id"],
                    ),
                )
            return False
        conn.execute(
            """INSERT INTO picks
               (match_date, kickoff, league, home, away, match_url, market, selection,
                h_xg, a_xg, cal_prob, min_odds, live_odds, ev, tier, status, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'PENDING', ?)""",
            (
                pick["match_date"], pick["kickoff"], pick["league"],
                pick["home"], pick["away"], pick.get("match_url", ""),
                pick["market"], pick["selection"],
                pick["h_xg"], pick["a_xg"], pick["cal_prob"], pick["min_odds"],
                pick.get("live_odds"), pick.get("ev"), pick["tier"], now,
            ),
        )
        return True


def record_settled_match(m: dict):
    now = datetime.datetime.utcnow().isoformat(timespec="seconds") + "Z"
    with get_conn() as conn:
        conn.execute(
            """INSERT OR IGNORE INTO settled_matches
               (match_date, league, home, away, h_xg, a_xg, hg, ag, ht_h, ht_a, recorded_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                m["match_date"], m["league"], m["home"], m["away"],
                m["h_xg"], m["a_xg"], m["hg"], m["ag"],
                m.get("ht_h"), m.get("ht_a"), now,
            ),
        )


def get_global_calibration_scales(prior_h: float = 0.949, prior_a: float = 0.963, prior_n: float = 300.0):
    """Dynamic Empirical Bayes global Home/Away xG calibration learned from settled_matches."""
    with get_conn() as conn:
        row = conn.execute(
            "SELECT COUNT(*) as n, SUM(h_xg) as shx, SUM(a_xg) as sax, SUM(hg) as shg, SUM(ag) as sag FROM settled_matches"
        ).fetchone()
    n = float(row["n"] or 0)
    if n < 20 or not row["shx"] or not row["sax"]:
        return prior_h, prior_a
    emp_h = float(row["shg"]) / float(row["shx"])
    emp_a = float(row["sag"]) / float(row["sax"])
    w = n / (n + prior_n)
    h_sc = max(0.85, min(1.05, (1.0 - w) * prior_h + w * emp_h))
    a_sc = max(0.85, min(1.05, (1.0 - w) * prior_a + w * emp_a))
    return round(h_sc, 4), round(a_sc, 4)


def get_league_shrinkage_multipliers(min_matches: int = 10, prior_weight: float = 12.0) -> dict:
    """
    Empirical Bayes league-level goal multiplier shrinkage.
    Activates automatically for any league with >= min_matches settled in SQLite.
    """
    h_sc, a_sc = get_global_calibration_scales()
    with get_conn() as conn:
        rows = conn.execute(
            """SELECT league, COUNT(*) as n,
                      SUM(hg + ag) as act_g,
                      SUM(h_xg * ? + a_xg * ?) as exp_g
               FROM settled_matches
               GROUP BY league
               HAVING n >= ?""",
            (h_sc, a_sc, min_matches),
        ).fetchall()
    out = {}
    for r in rows:
        exp_g = float(r["exp_g"] or 0.0)
        act_g = float(r["act_g"] or 0.0)
        if exp_g > 0:
            # Gamma-Poisson conjugate shrinkage toward 1.0
            mult = (prior_weight * 1.0 + act_g) / (prior_weight + exp_g)
            out[r["league"]] = max(0.80, min(1.25, mult))
    return out


def log_run(run_type: str, started_at: str, summary: str, ok: bool = True):
    finished_at = datetime.datetime.utcnow().isoformat(timespec="seconds") + "Z"
    with get_conn() as conn:
        conn.execute(
            "INSERT INTO runs (run_type, started_at, finished_at, summary, ok) VALUES (?, ?, ?, ?, ?)",
            (run_type, started_at, finished_at, summary, 1 if ok else 0),
        )


def list_picks(status: str = None, market: str = None, tier: str = None, limit: int = 200) -> list:
    q = "SELECT * FROM picks WHERE 1=1"
    args = []
    if status and status != "ALL":
        q += " AND status=?"
        args.append(status)
    if market and market != "ALL":
        q += " AND market=?"
        args.append(market)
    if tier and tier != "ALL":
        q += " AND tier=?"
        args.append(tier)
    q += " ORDER BY match_date ASC, kickoff ASC, COALESCE(ev, -9) DESC LIMIT ?"
    args.append(limit)
    with get_conn() as conn:
        return [dict(r) for r in conn.execute(q, args).fetchall()]


def get_stats() -> dict:
    with get_conn() as conn:
        tot = conn.execute(
            """SELECT
                 COUNT(*) as total,
                 SUM(CASE WHEN status='PENDING' THEN 1 ELSE 0 END) as pending,
                 SUM(CASE WHEN status='WON' THEN 1 ELSE 0 END) as won,
                 SUM(CASE WHEN status='LOST' THEN 1 ELSE 0 END) as lost,
                 COALESCE(SUM(CASE WHEN status IN ('WON','LOST') THEN pnl ELSE 0 END), 0.0) as pnl,
                 SUM(CASE WHEN tier='VALUE' AND status='PENDING' THEN 1 ELSE 0 END) as value_pending
               FROM picks"""
        ).fetchone()
        by_mkt = conn.execute(
            """SELECT market,
                      COUNT(*) as total,
                      SUM(CASE WHEN status='PENDING' THEN 1 ELSE 0 END) as pending,
                      SUM(CASE WHEN status='WON' THEN 1 ELSE 0 END) as won,
                      SUM(CASE WHEN status='LOST' THEN 1 ELSE 0 END) as lost,
                      COALESCE(SUM(CASE WHEN status IN ('WON','LOST') THEN pnl ELSE 0 END), 0.0) as pnl
               FROM picks
               GROUP BY market
               ORDER BY won DESC, total DESC"""
        ).fetchall()
        last_runs = conn.execute(
            "SELECT * FROM runs ORDER BY id DESC LIMIT 10"
        ).fetchall()
        settled_cnt = conn.execute("SELECT COUNT(*) as c FROM settled_matches").fetchone()["c"]

    settled = (tot["won"] or 0) + (tot["lost"] or 0)
    win_rate = (100.0 * (tot["won"] or 0) / settled) if settled else 0.0
    roi = (100.0 * (tot["pnl"] or 0.0) / settled) if settled else 0.0

    markets_list = []
    for r in by_mkt:
        s = (r["won"] or 0) + (r["lost"] or 0)
        markets_list.append({
            "market": r["market"],
            "total": r["total"],
            "pending": r["pending"] or 0,
            "won": r["won"] or 0,
            "lost": r["lost"] or 0,
            "win_rate": round(100.0 * (r["won"] or 0) / s, 1) if s else None,
            "pnl": round(r["pnl"] or 0.0, 2),
            "roi": round(100.0 * (r["pnl"] or 0.0) / s, 1) if s else None,
        })

    return {
        "total": tot["total"] or 0,
        "pending": tot["pending"] or 0,
        "value_pending": tot["value_pending"] or 0,
        "won": tot["won"] or 0,
        "lost": tot["lost"] or 0,
        "settled": settled,
        "win_rate": round(win_rate, 1),
        "pnl": round(tot["pnl"] or 0.0, 2),
        "roi": round(roi, 1),
        "settled_matches_db": settled_cnt,
        "by_market": markets_list,
        "recent_runs": [dict(r) for r in last_runs],
    }
