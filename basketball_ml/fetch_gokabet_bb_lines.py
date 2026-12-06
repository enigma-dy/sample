"""
Fetch live upcoming Basketball Q1 & 1st-Half 'Both Teams To Score At Least X Points'
bookmaker lines and Yes/No odds from GokaBet (BetConstruct public Swarm feed, read-only).
Also grabs each game's main Total line if present.
Outputs: basketball_ml/gokabet_bb_lines.csv
"""

import asyncio
import csv
import datetime
import json
import os

import websockets

DIR = os.path.dirname(os.path.abspath(__file__))
OUT_CSV = os.path.join(DIR, "gokabet_bb_lines.csv")

SWARM_URL = "wss://eu-swarm-newm.betconstruct.com/"
SITE_ID = 18778256


async def rpc(ws, command: str, params: dict, rid: str) -> dict:
    await ws.send(json.dumps({"command": command, "params": params, "rid": rid}))
    while True:
        msg = json.loads(await ws.recv())
        if msg.get("rid") == rid:
            return msg


async def fetch_lines():
    async with websockets.connect(SWARM_URL, max_size=50 * 1024 * 1024) as ws:
        sess = await rpc(
            ws, "request_session",
            {"language": "eng", "site_id": SITE_ID, "source": 6}, "r1",
        )
        if sess.get("code") != 0:
            raise RuntimeError(f"GokaBet Swarm session failed: {sess}")

        resp = await rpc(
            ws,
            "get",
            {
                "source": "betting",
                "what": {
                    "region": ["name"],
                    "competition": ["name"],
                    "game": ["id", "team1_name", "team2_name", "start_ts"],
                    "market": ["id", "type", "name", "base", "main_order"],
                    "event": ["name", "base", "price"],
                },
                "where": {
                    "sport": {"alias": "Basketball"},
                    "game": {"@or": [{"visible_in_prematch": 1}, {"type": {"@in": [0, 2]}}]},
                    "market": {
                        "type": {
                            "@in": [
                                "QuarterBothTeamToScore",
                                "HalfBothTeamToScore",
                                "MatchTotal",
                                "OverUnder",
                                "Total",
                                "P1P2",
                                "W1W2",
                            ]
                        }
                    },
                },
            },
            "r2",
        )

        regs = resp.get("data", {}).get("data", {}).get("region", {})
        rows = []
        for reg in regs.values():
            rname = reg.get("name", "")
            for comp in reg.get("competition", {}).values():
                cname = comp.get("name", "")
                for g in comp.get("game", {}).values():
                    gid = g["id"]
                    home = g.get("team1_name", "")
                    away = g.get("team2_name", "")
                    ts = int(g.get("start_ts") or 0)
                    dt_wat = (
                        datetime.datetime.fromtimestamp(ts + 3600, tz=datetime.timezone.utc).strftime("%Y-%m-%d %H:%M")
                        if ts > 0 else ""
                    )

                    mkts = g.get("market", {}).values()
                    # Find main game total line (closest Over/Under to 1.85-1.95 balanced odds)
                    best_tot_line = None
                    best_tot_diff = 999.0
                    p1_odds, p2_odds = None, None
                    both_mkts = []

                    for m in mkts:
                        tp = m.get("type", "")
                        nm = str(m.get("name", ""))
                        base = m.get("base")
                        evs = list((m.get("event") or {}).values())

                        if tp in ("QuarterBothTeamToScore", "HalfBothTeamToScore") and base is not None:
                            yes_o = next((float(e["price"]) for e in evs if str(e.get("name", "")).lower() == "yes" and e.get("price")), None)
                            no_o = next((float(e["price"]) for e in evs if str(e.get("name", "")).lower() == "no" and e.get("price")), None)
                            if yes_o or no_o:
                                both_mkts.append((
                                    "Q1" if tp == "QuarterBothTeamToScore" else "H1",
                                    int(round(float(base))),
                                    yes_o,
                                    no_o,
                                ))
                        elif tp in ("MatchTotal", "OverUnder", "Total") and base is not None and "quarter" not in nm.lower() and "half" not in nm.lower() and "team" not in nm.lower():
                            prices = [float(e["price"]) for e in evs if e.get("price")]
                            if len(prices) == 2:
                                diff = abs(prices[0] - prices[1])
                                if diff < best_tot_diff and 90 <= float(base) <= 270:
                                    best_tot_diff = diff
                                    best_tot_line = float(base)
                        elif tp in ("P1P2", "W1W2") and "quarter" not in nm.lower() and "half" not in nm.lower():
                            for e in evs:
                                en = str(e.get("name", "")).strip()
                                if en in ("W1", "1", home) and e.get("price"):
                                    p1_odds = float(e["price"])
                                elif en in ("W2", "2", away) and e.get("price"):
                                    p2_odds = float(e["price"])

                    if not both_mkts:
                        continue

                    # Implied home win prob from moneyline if available
                    bm_home_prob = ""
                    if p1_odds and p2_odds and p1_odds > 1.0 and p2_odds > 1.0:
                        raw1, raw2 = 1.0 / p1_odds, 1.0 / p2_odds
                        bm_home_prob = round(raw1 / (raw1 + raw2), 4)

                    for mtype, line, yes_o, no_o in both_mkts:
                        rows.append({
                            "goka_game_id": gid,
                            "kickoff_wat": dt_wat,
                            "ts": ts,
                            "region": rname,
                            "competition": cname,
                            "home": home,
                            "away": away,
                            "market": mtype,
                            "line": line,
                            "yes_odds": yes_o if yes_o is not None else "",
                            "no_odds": no_o if no_o is not None else "",
                            "bm_total_line": best_tot_line if best_tot_line is not None else "",
                            "bm_home_prob": bm_home_prob,
                        })

        rows.sort(key=lambda r: (r["ts"], r["home"], r["market"], r["line"]))
        fields = [
            "goka_game_id", "kickoff_wat", "ts", "region", "competition",
            "home", "away", "market", "line", "yes_odds", "no_odds",
            "bm_total_line", "bm_home_prob",
        ]
        with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)

        n_games = len({r["goka_game_id"] for r in rows})
        print(f"Saved {len(rows)} GokaBet Q1/H1 Both-Teams market lines across {n_games} games -> {OUT_CSV}")


if __name__ == "__main__":
    asyncio.run(fetch_lines())
