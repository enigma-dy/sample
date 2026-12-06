"""
Build a multi-season Ice Hockey dataset (2019-2027, ~8,300 NHL regular-season games)
directly from the official public NHL API (api-web.nhle.com) — zero auth, zero proxy needed.
Saves to hockey_ml/nhl_games.json and hockey_ml/nhl_games.csv.
"""

import csv
import json
import os
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
JSON_PATH = os.path.join(OUT_DIR, "nhl_games.json")
CSV_PATH = os.path.join(OUT_DIR, "nhl_games.csv")

TEAMS = [
    "ANA", "ARI", "BOS", "BUF", "CAR", "CBJ", "CGY", "CHI", "COL", "DAL", "DET",
    "EDM", "FLA", "LAK", "MIN", "MTL", "NJD", "NSH", "NYI", "NYR", "OTT",
    "PHI", "PIT", "SEA", "SJS", "STL", "TBL", "TOR", "UTA", "VAN", "VGK", "WPG", "WSH",
]
SEASONS = ["20192020", "20202021", "20212022", "20222023", "20232024", "20242025", "20252026", "20262027"]
HEADERS = {"User-Agent": "Mozilla/5.0"}


def fetch_team_season(args):
    tm, seas = args
    url = f"https://api-web.nhle.com/v1/club-schedule-season/{tm}/{seas}"
    try:
        req = urllib.request.Request(url, headers=HEADERS)
        with urllib.request.urlopen(req, timeout=15) as r:
            d = json.loads(r.read().decode("utf-8", errors="replace"))
        out = []
        for g in d.get("games") or []:
            if g.get("gameType") != 2:  # Regular season only
                continue
            if g.get("gameState") not in ("OFF", "FINAL"):
                continue
            ht = g.get("homeTeam") or {}
            at = g.get("awayTeam") or {}
            if "score" not in ht or "score" not in at:
                continue
            lpt = (g.get("gameOutcome") or {}).get("lastPeriodType", "REG")
            hs, as_ = int(ht["score"]), int(at["score"])
            is_reg = 1 if lpt == "REG" else 0
            if is_reg:
                reg_h, reg_a = hs, as_
            else:
                m = min(hs, as_)
                reg_h, reg_a = m, m
            out.append({
                "id": g["id"],
                "season": seas,
                "date": g["gameDate"],
                "home": ht.get("abbrev", ""),
                "away": at.get("abbrev", ""),
                "hs": hs,
                "as": as_,
                "reg_h": reg_h,
                "reg_a": reg_a,
                "lpt": lpt,
                "is_reg": is_reg,
            })
        return out
    except Exception:
        return []


def build():
    tasks = [(tm, s) for s in SEASONS for tm in TEAMS]
    with ThreadPoolExecutor(max_workers=20) as ex:
        chunks = list(ex.map(fetch_team_season, tasks))
    by_id = {}
    for ch in chunks:
        for g in ch:
            by_id[g["id"]] = g
    games = sorted(by_id.values(), key=lambda x: (x["date"], x["id"]))

    with open(JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(games, f)

    fields = ["id", "season", "date", "home", "away", "hs", "as", "reg_h", "reg_a", "lpt", "is_reg"]
    with open(CSV_PATH, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(games)

    by_s = defaultdict(lambda: [0, 0])
    for g in games:
        by_s[g["season"]][g["is_reg"]] += 1
    print(f"Saved {len(games)} NHL regular-season games to {CSV_PATH}")
    for s in SEASONS:
        ot, reg = by_s[s]
        tot = ot + reg
        if tot:
            print(f"  {s}: {tot:>4} games | REG (12): {reg:>4} ({100*reg/tot:5.1f}%) | OT/SO: {ot:>3} ({100*ot/tot:4.1f}%)")


if __name__ == "__main__":
    build()
