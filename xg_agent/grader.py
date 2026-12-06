"""Auto-grader: settles pending picks using xGaura FT + HT scores and feeds Bayesian learning DB."""

import datetime
import re
import db
import engine


def fetch_ht_score(match_url: str):
    if not match_url:
        return None, None
    try:
        body = engine.fetch_text(match_url, timeout=12)
        m = re.search(r"Half-time\s+(\d+)\s*[–-]\s*(\d+)", body)
        if m:
            return int(m.group(1)), int(m.group(2))
    except Exception:
        pass
    return None, None


def evaluate_market(market: str, hg: int, ag: int, ht_h, ht_a):
    tg = hg + ag
    if market == "Away Team Under 1.5":
        return ag <= 1
    if market == "Over 1.5 Goals":
        return tg >= 2
    if market == "Over 2.5 Goals":
        return tg >= 3
    if market == "Over 3.5 Goals":
        return tg >= 4
    if market == "Under 3.5 Goals":
        return tg <= 3
    if market == "Under 2.5 Goals":
        return tg <= 2
    if market == "Under 1.5 Goals":
        return tg <= 1
    if market == "BTTS - No (NG)":
        return (hg == 0 or ag == 0)
    if market == "Full Time Draw":
        return hg == ag
    if market == "Home Straight Win":
        return hg > ag
    if market == "Away Straight Win":
        return ag > hg
    if market == "GG + Over 2.5":
        return (hg >= 1 and ag >= 1 and tg >= 3)
    if market == "1st Half Draw":
        if ht_h is None or ht_a is None:
            return None
        return ht_h == ht_a
    if market == "1st Half Under 0.5":
        if ht_h is None or ht_a is None:
            return None
        return (ht_h + ht_a) == 0
    if market == "1st Half Under 1.5":
        if ht_h is None or ht_a is None:
            return None
        return (ht_h + ht_a) <= 1
    return None


def run_grade() -> dict:
    started_at = datetime.datetime.utcnow().isoformat(timespec="seconds") + "Z"
    db.init_db()

    today = datetime.date.today()
    pages = [
        (today.isoformat(), "https://www.xgaura.com/today-predictions?all=1"),
        ((today - datetime.timedelta(days=1)).isoformat(), "https://www.xgaura.com/yesterday-predictions?all=1"),
    ]
    for back in (2, 3, 4):
        dt = (today - datetime.timedelta(days=back)).isoformat()
        pages.append((dt, f"https://www.xgaura.com/predictions/{dt}?all=1"))

    finished_map = {}
    recorded_matches = 0
    for dt_str, url in pages:
        try:
            raw = engine.fetch_text(url)
            for f in engine.parse_xgaura_page(raw, dt_str):
                if f["tg"] is not None and ("FT" in f["raw_status"].upper() or f["raw_status"] == "FT"):
                    key = (f["match_date"], f["home"], f["away"])
                    finished_map[key] = f
                    # Also index without date fallback in case UTC/WAT date shifted by 1 day
                    finished_map[(None, f["home"], f["away"])] = f
                    db.record_settled_match(f)
                    recorded_matches += 1
        except Exception:
            pass

    with db.get_conn() as conn:
        pending = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM picks WHERE status = 'PENDING' AND match_date <= ? ORDER BY match_date ASC, id ASC",
                (today.isoformat(),),
            ).fetchall()
        ]
    settled_now = 0
    won_now = 0
    ht_cache = {}
    now_iso = datetime.datetime.utcnow().isoformat(timespec="seconds") + "Z"

    with db.get_conn() as conn:
        for p in pending:
            res = finished_map.get((p["match_date"], p["home"], p["away"])) or finished_map.get((None, p["home"], p["away"]))
            if not res:
                continue
            hg, ag = res["hg"], res["ag"]
            ht_h = ht_a = None
            needs_ht = p["market"].startswith("1st Half")
            if needs_ht:
                murl = res.get("match_url") or p.get("match_url") or ""
                if murl not in ht_cache:
                    ht_cache[murl] = fetch_ht_score(murl)
                ht_h, ht_a = ht_cache[murl]

            outcome = evaluate_market(p["market"], hg, ag, ht_h, ht_a)
            if outcome is None:
                continue

            status = "WON" if outcome else "LOST"
            used_odds = p["live_odds"] if p["live_odds"] else p["min_odds"]
            pnl = round((used_odds - 1.0) if outcome else -1.0, 4)
            ft_str = f"{hg}-{ag}"
            ht_str = f"{ht_h}-{ht_a}" if (ht_h is not None and ht_a is not None) else ""

            conn.execute(
                "UPDATE picks SET status=?, ft_score=?, ht_score=?, pnl=?, settled_at=? WHERE id=?",
                (status, ft_str, ht_str, pnl, now_iso, p["id"]),
            )
            settled_now += 1
            if outcome:
                won_now += 1

    summary = f"Graded {settled_now} picks ({won_now} won, {settled_now - won_now} lost) | Recorded {recorded_matches} FT matches"
    db.log_run("grade", started_at, summary, ok=True)
    return {"settled": settled_now, "won": won_now, "recorded_matches": recorded_matches, "summary": summary}
