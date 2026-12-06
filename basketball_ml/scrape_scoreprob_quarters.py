"""
Worldwide Basketball Scraper (scoreprob.com/basketball)
Scrapes historical finished games (with Q1/Q2/Q3/Q4 & 1st-Half scores) and upcoming games
with pre-match expected scores, total lines, and probabilities.
Caches incrementally so re-runs only fetch new games.
"""

import csv
import datetime
import html as html_lib
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor

import requests

DIR = os.path.dirname(os.path.abspath(__file__))
CACHE_JSON = os.path.join(DIR, "scoreprob_bb_quarters.json")
HIST_CSV = os.path.join(DIR, "scoreprob_bb_quarters.csv")
UPCOMING_CSV = os.path.join(DIR, "scoreprob_bb_upcoming.csv")

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    )
}

DAYS_BACK = 25
DAYS_AHEAD = 2
MAX_FETCH_PER_RUN = 2500


def parse_day_page(date_str, html_txt):
    """Parse all finished ('done') and upcoming ('up') rows from a daily scoreprob basketball page."""
    rows_out = []
    if not html_txt:
        return rows_out

    for grp in html_txt.split('<div class="bb-group-head">')[1:]:
        lg_m = re.search(r'<b style="font-size: 15px">([^<]+)</b>', grp)
        ct_m = re.search(r'<span class="bb-muted bb-small">([^<·]+)', grp)
        league = html_lib.unescape(lg_m.group(1).strip()) if lg_m else "Unknown"
        country = html_lib.unescape(ct_m.group(1).strip()) if ct_m else "Unknown"

        for row in grp.split('<div class="bb-row ')[1:]:
            head = row[:700]
            st_m = re.search(r'data-state="([^"]+)"', head)
            state = st_m.group(1) if st_m else ""
            if state not in ("done", "up"):
                continue

            gid_m = re.search(r'data-g="(\d+)"', head)
            lgid_m = re.search(r'data-league="(\d+)"', head)
            teams_m = re.search(r'data-teams="(\d+),(\d+)"', head)
            ts_m = re.search(r'data-ts="(\d+)"', head)
            url_m = re.search(r'href="(https://scoreprob\.com/basketball/game/[^"]+)"', head)
            if not gid_m or not url_m:
                continue

            gid = gid_m.group(1)
            league_id = lgid_m.group(1) if lgid_m else ""
            home_id = teams_m.group(1) if teams_m else ""
            away_id = teams_m.group(2) if teams_m else ""
            ts = int(ts_m.group(1)) if ts_m else 0
            game_url = url_m.group(1)

            nms = re.findall(r'<span class="nm"[^>]*>([^<]+)</span>', row)
            if len(nms) < 2:
                continue
            home = html_lib.unescape(nms[0].strip())
            away = html_lib.unescape(nms[1].strip())

            # Final scores if done
            hs_m = re.search(r'data-hs[^>]*>(\d+)<', row)
            as_m = re.search(r'data-as[^>]*>(\d+)<', row)
            home_score = int(hs_m.group(1)) if hs_m else None
            away_score = int(as_m.group(1)) if as_m else None

            # Pre-match expected scores e.g. "120–113 expected"
            exp_m = re.search(r'class="bb-expl"[^>]*>(\d+)[–\-](\d+)\s*expected', row)
            exp_home = float(exp_m.group(1)) if exp_m else None
            exp_away = float(exp_m.group(2)) if exp_m else None

            # Pre-match win probs & total line
            hp_m = re.search(r'<div class="bb-pcts"><span class="h">(\d+)%</span><span class="a">(\d+)%</span>', row)
            home_prob = float(hp_m.group(1)) / 100.0 if hp_m else None

            pk_m = re.search(r'data-pk="([^"]+)"', head)
            total_line = None
            pick_over = None
            if pk_m:
                try:
                    pk = json.loads(html_lib.unescape(pk_m.group(1)))
                    if pk.get("tl") is not None:
                        total_line = float(pk["tl"])
                    if pk.get("o") is not None:
                        pick_over = int(pk["o"])
                except Exception:
                    pass

            pcts = [int(x) for x in re.findall(r'>(\d{2})%<', row)]
            over_prob = float(pcts[2]) / 100.0 if len(pcts) >= 3 else None

            rows_out.append({
                "game_id": gid,
                "date": date_str,
                "ts": ts,
                "state": state,
                "country": country,
                "league": league,
                "league_id": league_id,
                "home_id": home_id,
                "away_id": away_id,
                "home": home,
                "away": away,
                "home_score": home_score,
                "away_score": away_score,
                "exp_home": exp_home,
                "exp_away": exp_away,
                "home_prob": home_prob,
                "total_line": total_line,
                "over_prob": over_prob,
                "pick_over": pick_over,
                "url": game_url,
            })
    return rows_out


def fetch_day(date_str):
    url = f"https://scoreprob.com/basketball?date={date_str}"
    try:
        r = requests.get(url, headers=HEADERS, timeout=20)
        if r.status_code != 200:
            return []
        return parse_day_page(date_str, r.text)
    except Exception:
        return []


def fetch_quarters_batch(games, cache, max_workers=5):
    """Fetch Q1..Q4 scores politely with retry/backoff on 429 and periodic checkpointing."""
    session = requests.Session()
    session.headers.update(HEADERS)
    adapter = requests.adapters.HTTPAdapter(pool_connections=max_workers, pool_maxsize=max_workers)
    session.mount("https://", adapter)

    def _one(g):
        for attempt in range(4):
            try:
                time.sleep(0.08)
                r = session.get(g["url"], timeout=15)
                if r.status_code == 429 or r.status_code >= 500:
                    time.sleep(1.0 * (attempt + 1))
                    continue
                if r.status_code != 200:
                    return g, None
                qs = dict(re.findall(r'data-q="([^"]+)">(\d+)<', r.text))
                if not qs:
                    return g, None
                return g, {k: int(v) for k, v in qs.items()}
            except Exception:
                time.sleep(0.5 * (attempt + 1))
        return g, None

    ok = 0
    t0 = time.time()
    total = len(games)
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        for i, (g, qs) in enumerate(ex.map(_one, games), 1):
            gid = g["game_id"]
            rec = dict(cache.get(gid, g))
            if qs:
                rec.update(qs)
                ok += 1
            cache[gid] = rec
            if i % 300 == 0 or i == total:
                elapsed = time.time() - t0
                with open(CACHE_JSON, "w", encoding="utf-8") as f:
                    json.dump(cache, f)
                print(f"  Fetched {i}/{total} game pages ({ok} with quarters, {i/max(0.1,elapsed):.1f}/s) in {elapsed:.1f}s")
    return ok


def main():
    t_start = time.time()
    today = datetime.date.today()

    # Load existing cache
    cache = {}
    if os.path.exists(CACHE_JSON):
        with open(CACHE_JSON, "r", encoding="utf-8") as f:
            cache = json.load(f)
        print(f"Loaded {len(cache)} cached games from {CACHE_JSON}")

    # Build date list
    dates = [
        (today - datetime.timedelta(days=d)).isoformat()
        for d in range(DAYS_BACK, -DAYS_AHEAD - 1, -1)
    ]
    print(f"Fetching {len(dates)} daily index pages ({dates[0]} to {dates[-1]})...")

    with ThreadPoolExecutor(max_workers=12) as ex:
        day_chunks = list(ex.map(fetch_day, dates))

    all_seen = {}
    for ch in day_chunks:
        for g in ch:
            all_seen[g["game_id"]] = g

    done_games = [g for g in all_seen.values() if g["state"] == "done"]
    up_games = [g for g in all_seen.values() if g["state"] == "up"]
    print(f"Found {len(done_games)} finished games and {len(up_games)} upcoming games.")

    # Only fetch quarter details for finished games not already cached with quarters (newest first)
    need_q = [
        g for g in done_games
        if g["game_id"] not in cache or "home_q1" not in cache[g["game_id"]]
    ]
    need_q.sort(key=lambda x: (x["date"], x["ts"]), reverse=True)
    if len(need_q) > MAX_FETCH_PER_RUN:
        need_q = need_q[:MAX_FETCH_PER_RUN]
    print(f"Fetching quarter scores politely for {len(need_q)} most recent missing games...")

    if need_q:
        fetch_quarters_batch(need_q, cache, max_workers=5)

    # Update metadata for already cached games if needed
    for g in done_games:
        gid = g["game_id"]
        if gid in cache:
            for k in ("exp_home", "exp_away", "home_prob", "total_line", "over_prob", "country", "league"):
                if cache[gid].get(k) is None and g.get(k) is not None:
                    cache[gid][k] = g[k]

    with open(CACHE_JSON, "w", encoding="utf-8") as f:
        json.dump(cache, f)

    # Export clean historical CSV (only games with valid Q1 & Q2 scores)
    hist_rows = []
    for rec in cache.values():
        if rec.get("state") != "done":
            continue
        hq1 = rec.get("home_q1")
        aq1 = rec.get("away_q1")
        hq2 = rec.get("home_q2")
        aq2 = rec.get("away_q2")
        hq3 = rec.get("home_q3")
        aq3 = rec.get("away_q3")
        hq4 = rec.get("home_q4")
        aq4 = rec.get("away_q4")
        if hq1 is None or aq1 is None:
            continue
        # Detect 4-quarter vs 2-half format (NCAA Men's stores halves in q2/q4 with q1=0, q3=0)
        has_4q = (hq2 is not None and aq2 is not None and hq3 is not None and aq3 is not None
                  and hq4 is not None and aq4 is not None
                  and (hq1 + aq1) > 0 and (hq2 + aq2) > 0 and (hq3 + aq3) > 0 and (hq4 + aq4) > 0)
        if has_4q:
            h_h1 = hq1 + hq2
            a_h1 = aq1 + aq2
        else:
            ht = rec.get("home_total") or rec.get("home_score") or 0
            if hq2 is not None and hq4 is not None and (hq1 + aq1) == 0 and (hq3 + aq3) == 0 and (hq2 + aq2) > 0:
                # NCAA Men's 2-half format: q2 = 1st half, q4 = 2nd half
                h_h1 = hq2
                a_h1 = aq2
            elif hq2 is not None and abs((hq1 + hq2) - ht) <= 2 and (hq3 or 0) == 0:
                h_h1 = hq1
                a_h1 = aq1
            else:
                continue

        hist_rows.append({
            "game_id": rec["game_id"],
            "date": rec["date"],
            "ts": rec.get("ts", 0),
            "country": rec.get("country", ""),
            "league": rec.get("league", ""),
            "league_id": rec.get("league_id", ""),
            "home_id": rec.get("home_id", ""),
            "away_id": rec.get("away_id", ""),
            "home": rec.get("home", ""),
            "away": rec.get("away", ""),
            "has_4q": int(has_4q),
            "home_q1": hq1 if has_4q else "",
            "away_q1": aq1 if has_4q else "",
            "home_q2": hq2 if has_4q else "",
            "away_q2": aq2 if has_4q else "",
            "home_h1": h_h1,
            "away_h1": a_h1,
            "home_score": rec.get("home_total") or rec.get("home_score") or 0,
            "away_score": rec.get("away_total") or rec.get("away_score") or 0,
            "exp_home": rec.get("exp_home") if rec.get("exp_home") is not None else "",
            "exp_away": rec.get("exp_away") if rec.get("exp_away") is not None else "",
            "home_prob": rec.get("home_prob") if rec.get("home_prob") is not None else "",
            "total_line": rec.get("total_line") if rec.get("total_line") is not None else "",
            "over_prob": rec.get("over_prob") if rec.get("over_prob") is not None else "",
        })

    hist_rows.sort(key=lambda x: (x["ts"], x["date"], x["game_id"]))
    hist_fields = [
        "game_id", "date", "ts", "country", "league", "league_id",
        "home_id", "away_id", "home", "away", "has_4q",
        "home_q1", "away_q1", "home_q2", "away_q2", "home_h1", "away_h1",
        "home_score", "away_score", "exp_home", "exp_away",
        "home_prob", "total_line", "over_prob",
    ]
    with open(HIST_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=hist_fields)
        w.writeheader()
        w.writerows(hist_rows)

    # Export upcoming games CSV
    up_games.sort(key=lambda x: (x["ts"], x["date"], x["game_id"]))
    up_fields = [
        "game_id", "date", "ts", "country", "league", "league_id",
        "home_id", "away_id", "home", "away",
        "exp_home", "exp_away", "home_prob", "total_line", "over_prob", "url",
    ]
    with open(UPCOMING_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=up_fields)
        w.writeheader()
        for g in up_games:
            w.writerow({k: ("" if g.get(k) is None else g.get(k)) for k in up_fields})

    n_4q = sum(1 for r in hist_rows if r["has_4q"] == 1)
    n_2h = sum(1 for r in hist_rows if r["has_4q"] == 0)
    print(f"\nSaved {len(hist_rows)} historical games ({n_4q} 4-quarter, {n_2h} 2-half) -> {HIST_CSV}")
    print(f"Saved {len(up_games)} upcoming games -> {UPCOMING_CSV}")
    print(f"Done in {time.time() - t_start:.1f}s.")


if __name__ == "__main__":
    main()
