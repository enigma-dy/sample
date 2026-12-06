"""Data sources & team matching for the First 10 Minutes Corners Under(1.5) predictor."""

from __future__ import annotations

import datetime
import json
import os
import re
import sqlite3
import subprocess
import time
import unicodedata
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "corners_10m.db"

UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)
HEADERS = {"User-Agent": UA}


# ---------------------------------------------------------------------------
# Strict team-name matching (with category guards)
# ---------------------------------------------------------------------------

def _category(s: str) -> tuple[bool, bool, bool, bool, bool]:
    sl = (s or "").lower().replace("womеn", "women")
    return (
        "women" in sl or "(w)" in sl,
        "u19" in sl,
        "u23" in sl,
        "u21" in sl,
        "reserves" in sl or "res." in sl,
    )


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFD", (s or "").lower())
    s = "".join(c for c in s if unicodedata.category(c) != "Mn")
    s = s.replace("(w)", " ").replace("women", " ").replace("womеn", " ")
    s = re.sub(
        r"\b(fc|sc|cf|cd|ac|ca|club|sports|fk|rc|cr|es|ce|ss|ssu|vfl|1|sv|ud|sd|"
        r"rcd|as|us|afc|u23|u19|u21|reserves|res|town|city|united|utd|rovers|"
        r"wanderers|athletic|sporting|deportivo|atletico|real|inter|dynamo|"
        r"olympique|hapoel|maccabi|sp|rj|ba|mg|ec|se|pa|fb|04|1921|edinburgh|"
        r"glasgow|buenos|aires|albion|hove)\b",
        " ",
        s,
    )
    return re.sub(r"[^a-z0-9]+", " ", s).strip()


def team_sim(a: str, b: str) -> float:
    if _category(a) != _category(b):
        return 0.0
    sa, sb = set(_norm(a).split()), set(_norm(b).split())
    if not sa or not sb:
        return 0.0
    inter = 0.0
    for w in sa:
        if w in sb:
            inter += 1.0
        elif len(w) >= 4 and any(len(w2) >= 4 and (w in w2 or w2 in w) for w2 in sb):
            inter += 0.85
    return inter / max(len(sa), len(sb))


def match_fixture(home: str, away: str, pool: list[dict], home_key: str = "home", away_key: str = "away", min_side: float = 0.45):
    best, bs = None, 0.0
    for c in pool:
        ch, ca = c.get(home_key, ""), c.get(away_key, "")
        s1h, s1a = team_sim(home, ch), team_sim(away, ca)
        s2h, s2a = team_sim(home, ca), team_sim(away, ch)
        s1 = (s1h + s1a) / 2.0 if (s1h >= min_side and s1a >= min_side) else 0.0
        s2 = (s2h + s2a) / 2.0 if (s2h >= min_side and s2a >= min_side) else 0.0
        s = max(s1, s2)
        if s > bs:
            bs, best = s, c
    return best


# ---------------------------------------------------------------------------
# BetConstruct live scanner (via Node.js v24 built-in WebSocket)
# ---------------------------------------------------------------------------

def fetch_betconstruct(days_ahead: int = 2) -> list[dict]:
    script = str(BASE_DIR / "bc_fetch.js")
    proc = subprocess.run(
        ["node", script, str(days_ahead)],
        capture_output=True,
        text=True,
        timeout=45,
        check=True,
    )
    return json.loads(proc.stdout)


# ---------------------------------------------------------------------------
# RatingBet live Under 9.5 Corners fetcher
# ---------------------------------------------------------------------------

def fetch_ratingbet(dates: list[str], line: str = "8-5") -> list[dict]:
    out: list[dict] = []
    seen = set()
    for dt in dates:
        url = f"https://ratingbet.com/football/corners-over-under-{line}/{dt}/"
        try:
            resp = requests.get(url, headers=HEADERS, timeout=15)
            if resp.status_code != 200:
                continue
            html = resp.text
        except Exception:
            continue

        parts = re.split(r'<div class="match-item\s+match-item_predictions', html)
        cur_league = ""
        for i, part in enumerate(parts):
            if i == 0:
                lg = re.findall(r'<span class="section-title">\s*(.*?)\s*</span>', part, re.S)
                if lg:
                    cur_league = re.sub(r"\s+", " ", lg[-1]).strip()
                continue
            teams = [
                re.sub(r"\s+", " ", t).strip()
                for t in re.findall(r'<span class="team-header__team-title[^"]*">(.*?)</span>', part, re.S)
            ]
            pcts = [int(p) for p in re.findall(r'match-item-market__percent">\s*(\d+)%\s*</span>', part)]
            if len(teams) >= 2 and len(pcts) >= 2:
                key = (dt, teams[0], teams[1])
                if key not in seen:
                    seen.add(key)
                    out.append({
                        "date": dt,
                        "league": cur_league,
                        "home": teams[0],
                        "away": teams[1],
                        "over_pct": pcts[0],
                        "under_pct": pcts[1],
                    })
            lg = re.findall(r'<span class="section-title">\s*(.*?)\s*</span>', part, re.S)
            if lg:
                cur_league = re.sub(r"\s+", " ", lg[-1]).strip()
    return out


# ---------------------------------------------------------------------------
# SmartBet live Under 8.5 / 9.5 Corners fetcher + pre-kickoff snapshot
# ---------------------------------------------------------------------------

def _find_trpc_items(obj):
    if isinstance(obj, dict):
        if "items" in obj and isinstance(obj["items"], list):
            return obj
        for v in obj.values():
            res = _find_trpc_items(v)
            if res:
                return res
    elif isinstance(obj, list):
        for x in obj:
            res = _find_trpc_items(x)
            if res:
                return res
    return None


def fetch_smartbet_corners(days_ahead: int = 6, values: tuple[str, ...] = ("8.5", "9.5"), max_pages: int = 6) -> list[dict]:
    now = datetime.datetime.utcnow()
    date_from = (now - datetime.timedelta(hours=2)).strftime("%Y-%m-%dT%H:%M:%S.000Z")
    date_to = (now + datetime.timedelta(days=days_ahead + 1)).strftime("%Y-%m-%dT23:59:59.999Z")
    out: list[dict] = []
    for page in range(1, max_pages + 1):
        inp = {
            "0": {
                "json": {
                    "date": date_from,
                    "toDate": date_to,
                    "search": "",
                    "types": ["corners-under"],
                    "values": list(values),
                    "sortBy": "probability",
                    "leagues": [],
                    "bookmakers": [],
                    "probability": 0,
                    "odds": 1.01,
                    "oddsMax": 5.0,
                    "ev": -100,
                    "statsForm": "LAST_10",
                    "side": "all",
                    "h2hRate": 0,
                    "hitRate": 0,
                    "allowRate": 0,
                    "allowTrend": "any",
                    "page": page,
                    "onlyResults": False,
                    "pricing": "selected",
                },
                "meta": {"values": {"date": ["Date"], "toDate": ["Date"]}, "v": 1},
            }
        }
        url = (
            "https://www.smartbet.gg/api/trpc/predictionsV2.getPredictions?batch=1&input="
            + urllib.parse.quote(json.dumps(inp, separators=(",", ":")))
        )
        try:
            r = requests.get(url, headers=HEADERS, timeout=15)
            if r.status_code != 200:
                break
            found = None
            for line in r.text.splitlines():
                if '"items":[' in line:
                    found = _find_trpc_items(json.loads(line))
                    break
            if not found or not found["items"]:
                break
            for it in found["items"]:
                fx = it.get("fixture") or {}
                out.append({
                    "fixture_id": str(it.get("fixtureId") or ""),
                    "kickoff_utc": fx.get("startingAt") or "",
                    "home": fx.get("homeTeamName") or "",
                    "away": fx.get("awayTeamName") or "",
                    "league": f"{fx.get('leagueCountry', '')} - {fx.get('leagueName', '')}".strip(" -"),
                    "line": str(it.get("value") or ""),
                    "prob": int(it.get("probability") or 0),
                    "hit10": float(it.get("hitRateSort") or 0.0),
                    "odds": float(it.get("odds") or 0.0),
                })
            pag = found.get("pagination") or {}
            if page >= pag.get("numberOfPages", 1):
                break
        except Exception:
            break

    # Snapshot to SQLite for future backtesting
    if out:
        conn = init_db()
        now_iso = datetime.datetime.utcnow().isoformat(timespec="seconds") + "Z"
        for row in out:
            conn.execute(
                """
                INSERT OR REPLACE INTO smartbet_snapshots
                (fixture_id, line, kickoff_utc, home, away, league, prob, hit10, odds, captured_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    row["fixture_id"],
                    row["line"],
                    row["kickoff_utc"],
                    row["home"],
                    row["away"],
                    row["league"],
                    row["prob"],
                    row["hit10"],
                    row["odds"],
                    now_iso,
                ),
            )
        conn.commit()
        conn.close()
    return out


# ---------------------------------------------------------------------------
# Optional TotalCorner .har / .html loader
# ---------------------------------------------------------------------------

def load_totalcorner_file(path: str | Path) -> list[dict]:
    p = Path(path)
    if not p.exists():
        return []
    raw = p.read_text(encoding="utf-8", errors="ignore")
    if p.suffix.lower() == ".har":
        d = json.loads(raw)
        html = ""
        for e in d.get("log", {}).get("entries", []):
            if e.get("request", {}).get("url", "").startswith("https://www.totalcorner.com/"):
                t = e.get("response", {}).get("content", {}).get("text", "")
                if len(t) > len(html):
                    html = t
    else:
        html = raw

    tables = re.findall(r"<table[^>]*>(.*?)</table>", html, re.S)
    if not tables:
        return []
    rows = re.findall(r"<tr[^>]*>(.*?)</tr>", tables[0], re.S)[1:]
    out = []
    for r in rows:
        tds = [
            re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", td)).strip()
            for td in re.findall(r"<td[^>]*>(.*?)</td>", r, re.S)
        ]
        if len(tds) < 12:
            continue
        try:
            out.append({
                "league": tds[1],
                "time": tds[2],
                "home": tds[3],
                "away": tds[5],
                "line": float(tds[6]),
                "avg": float(tds[7]),
                "over_pct": int(tds[8]),
                "under_pct": int(tds[9]),
                "tip": tds[10].strip(),
            })
        except Exception:
            continue
    return out


# ---------------------------------------------------------------------------
# SQLite storage + ESPN 0-10 min corner history & grader helper
# ---------------------------------------------------------------------------

def init_db() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS espn_matches (
            event_id TEXT PRIMARY KEY,
            match_date TEXT,
            home TEXT,
            away TEXT,
            home_norm TEXT,
            away_norm TEXT,
            total_corners INTEGER,
            c10_total INTEGER,
            c10_minutes TEXT,
            fetched_at TEXT
        );
        CREATE TABLE IF NOT EXISTS espn_days_fetched (
            day TEXT PRIMARY KEY,
            fetched_at TEXT
        );
        CREATE TABLE IF NOT EXISTS smartbet_snapshots (
            fixture_id TEXT,
            line TEXT,
            kickoff_utc TEXT,
            home TEXT,
            away TEXT,
            league TEXT,
            prob INTEGER,
            hit10 REAL,
            odds REAL,
            captured_at TEXT,
            PRIMARY KEY (fixture_id, line)
        );
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT,
            game_id INTEGER,
            kickoff_utc TEXT,
            region TEXT,
            competition TEXT,
            home TEXT,
            away TEXT,
            u15_odds REAL,
            u05_odds REAL,
            ft_corners_line REAL,
            rb_under_pct INTEGER,
            tc_under_pct INTEGER,
            model_p_u15 REAL,
            ev_u15 REAL,
            tier TEXT,
            status TEXT DEFAULT 'PENDING',
            actual_c10 INTEGER,
            actual_minutes TEXT,
            settled_at TEXT,
            UNIQUE(game_id)
        );
        """
    )
    conn.commit()
    return conn


def _fetch_espn_day_events(day_yyyymmdd: str) -> list[dict]:
    url = f"https://site.api.espn.com/apis/site/v2/sports/soccer/all/scoreboard?dates={day_yyyymmdd}"
    try:
        r = requests.get(url, headers=HEADERS, timeout=15)
        if r.status_code != 200:
            return []
        j = r.json()
    except Exception:
        return []
    out = []
    for ev in j.get("events", []):
        comp = (ev.get("competitions") or [None])[0]
        if not comp:
            continue
        if not comp.get("status", {}).get("type", {}).get("completed", False):
            continue
        home = next((c for c in comp.get("competitors", []) if c.get("homeAway") == "home"), {})
        away = next((c for c in comp.get("competitors", []) if c.get("homeAway") == "away"), {})
        out.append({
            "event_id": str(ev["id"]),
            "match_date": f"{day_yyyymmdd[:4]}-{day_yyyymmdd[4:6]}-{day_yyyymmdd[6:8]}",
            "home": home.get("team", {}).get("displayName", ""),
            "away": away.get("team", {}).get("displayName", ""),
        })
    return out


def fetch_espn_match_10m(event_id: str) -> tuple[int | None, int | None, str]:
    """Returns (total_corners, c10_total, c10_minutes_csv) if full corner commentary exists."""
    url = f"https://site.api.espn.com/apis/site/v2/sports/soccer/all/summary?event={event_id}"
    try:
        r = requests.get(url, headers=HEADERS, timeout=15)
        if r.status_code != 200:
            return None, None, ""
        j = r.json()
    except Exception:
        return None, None, ""

    box_c = 0
    for tm in j.get("boxscore", {}).get("teams", []):
        for st in tm.get("statistics", []):
            if st.get("name") == "wonCorners":
                try:
                    box_c += int(float(st["displayValue"]))
                except Exception:
                    pass

    all_c, c10 = [], []
    for c in (j.get("commentary") or []):
        txt = (c.get("text") or "").strip()
        tp = (c.get("play", {}).get("type", {}).get("text") or "").strip()
        if txt.startswith("Corner,") or tp.lower() == "corner":
            td = (c.get("time", {}).get("displayValue") or "").replace("'", "").strip()
            mm = re.match(r"^(\d+)", td)
            mn = int(mm.group(1)) if mm else None
            all_c.append(mn)
            if mn is not None and 1 <= mn <= 10:
                c10.append(mn)

    if not all_c:
        return None, None, ""
    return max(box_c, len(all_c)), len(c10), ",".join(str(m) for m in sorted(c10))


def sync_espn_history(days_back: int = 10) -> int:
    """Incrementally caches completed ESPN matches with 0-10' corner timelines."""
    conn = init_db()
    today = datetime.date.today()
    days_to_fetch = []
    for d in range(1, days_back + 1):
        dt = (today - datetime.timedelta(days=d)).strftime("%Y%m%d")
        row = conn.execute("SELECT 1 FROM espn_days_fetched WHERE day = ?", (dt,)).fetchone()
        if not row:
            days_to_fetch.append(dt)

    if not days_to_fetch:
        conn.close()
        return 0

    all_evs = []
    for dt in days_to_fetch:
        all_evs.extend(_fetch_espn_day_events(dt))

    # Filter out already stored event_ids
    existing = {r[0] for r in conn.execute("SELECT event_id FROM espn_matches").fetchall()}
    todo = [e for e in all_evs if e["event_id"] not in existing]

    added = 0
    if todo:
        def _worker(ev):
            tot, c10, mins = fetch_espn_match_10m(ev["event_id"])
            return (ev, tot, c10, mins)

        with ThreadPoolExecutor(max_workers=12) as ex:
            results = list(ex.map(_worker, todo))

        now_iso = datetime.datetime.utcnow().isoformat(timespec="seconds") + "Z"
        for ev, tot, c10, mins in results:
            if c10 is None:
                continue
            conn.execute(
                """
                INSERT OR IGNORE INTO espn_matches
                (event_id, match_date, home, away, home_norm, away_norm, total_corners, c10_total, c10_minutes, fetched_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ev["event_id"],
                    ev["match_date"],
                    ev["home"],
                    ev["away"],
                    _norm(ev["home"]),
                    _norm(ev["away"]),
                    tot,
                    c10,
                    mins,
                    now_iso,
                ),
            )
            added += 1

    now_iso = datetime.datetime.utcnow().isoformat(timespec="seconds") + "Z"
    for dt in days_to_fetch:
        conn.execute("INSERT OR REPLACE INTO espn_days_fetched (day, fetched_at) VALUES (?, ?)", (dt, now_iso))
    conn.commit()
    conn.close()
    return added


def get_team_10m_stats(conn: sqlite3.Connection, team_name: str) -> dict | None:
    """Returns recent 0-10 min corner stats for a team from cached ESPN matches."""
    rows = conn.execute("SELECT home, away, c10_total FROM espn_matches").fetchall()
    matched = []
    for r in rows:
        if team_sim(team_name, r["home"]) >= 0.65 or team_sim(team_name, r["away"]) >= 0.65:
            matched.append(r["c10_total"])
    if not matched:
        return None
    n = len(matched)
    u15_rate = sum(1 for x in matched if x <= 1) / n
    avg_c10 = sum(matched) / n
    return {"n": n, "u15_rate": u15_rate, "avg_c10": avg_c10}
