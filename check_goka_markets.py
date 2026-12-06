"""Query Gokabet BetConstruct public Swarm feed (read-only) for upcoming Top-5 league
fixtures to see which 1m / 10m markets and exact pre-match odds are offered.
"""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timezone

import websockets

SWARM_URL = "wss://eu-swarm-newm.betconstruct.com/"
SITE_ID = 18778256

# Top-5 league competition names on BetConstruct
TARGET_COMPS = {
    ("England", "Premier League"),
    ("Spain", "La Liga"),
    ("Spain", "LaLiga"),
    ("France", "Ligue 1"),
    ("Germany", "Bundesliga"),
    ("Italy", "Serie A"),
}


async def rpc(ws, command: str, params: dict, rid: str) -> dict:
    await ws.send(json.dumps({"command": command, "params": params, "rid": rid}))
    while True:
        raw = await ws.recv()
        msg = json.loads(raw)
        if msg.get("rid") == rid:
            return msg


async def main() -> None:
    async with websockets.connect(SWARM_URL, max_size=50 * 1024 * 1024) as ws:
        sess = await rpc(
            ws,
            "request_session",
            {"language": "eng", "site_id": SITE_ID, "source": 6},
            "r1",
        )
        if sess.get("code") != 0:
            print("Session failed:", sess)
            return

        # 1. Get football competitions
        tree = await rpc(
            ws,
            "get",
            {
                "source": "betting",
                "what": {
                    "sport": ["id", "name"],
                    "region": ["id", "name"],
                    "competition": ["id", "name"],
                    "game": ["id", "team1_name", "team2_name", "start_ts", "markets_count"],
                },
                "where": {
                    "sport": {"id": 1},
                    "game": {"@or": [{"visible_in_prematch": 1}, {"type": {"@in": [0, 2]}}]},
                },
            },
            "r2",
        )

        games = []
        sports = tree.get("data", {}).get("data", {}).get("sport", {})
        for sp in sports.values():
            for reg in sp.get("region", {}).values():
                rname = reg.get("name", "")
                for comp in reg.get("competition", {}).values():
                    cname = comp.get("name", "")
                    if rname in ("England", "Spain", "France", "Germany", "Italy") and cname in (
                        "Premier League", "LaLiga", "La Liga", "Ligue 1", "Bundesliga", "Serie A"
                    ):
                        for g in comp.get("game", {}).values():
                            ts = g.get("start_ts", 0)
                            dt = datetime.fromtimestamp(ts, tz=timezone.utc)
                            if datetime(2026, 12, 3, tzinfo=timezone.utc) <= dt <= datetime(2026, 12, 8, tzinfo=timezone.utc):
                                games.append({
                                    "league": f"{rname} - {cname}",
                                    "game_id": g["id"],
                                    "match": f"{g.get('team1_name')} vs {g.get('team2_name')}",
                                    "date_utc": dt.strftime("%Y-%m-%d %H:%M"),
                                    "markets_count": g.get("markets_count", 0),
                                })

        games.sort(key=lambda x: x["date_utc"])
        print(f"Found {len(games)} upcoming Top-5 fixtures on Gokabet BetConstruct (Dec 3-7):\n")

        # 2. Fetch markets for up to 15 upcoming games across all 5 leagues
        results = []
        for idx, g in enumerate(games[:20]):
            resp = await rpc(
                ws,
                "get",
                {
                    "source": "betting",
                    "what": {
                        "market": ["id", "type", "name", "base"],
                        "event": ["id", "name", "base", "price"],
                    },
                    "where": {"game": {"id": g["game_id"]}},
                },
                f"g{idx}",
            )
            mkts = resp.get("data", {}).get("data", {}).get("market", {})
            has_1m_fk = False
            has_1m_ti = False
            c10_u15 = None
            g10_u05 = None
            yc10_u05 = None
            fouls_line = None
            ti_line = None

            for m in mkts.values():
                nm = str(m.get("name", ""))
                tp = str(m.get("type", ""))
                low = (nm + " " + tp).lower()
                if ("free" in low and ("1 min" in low or "00:59" in low or "first min" in low)):
                    has_1m_fk = True
                if ("throw" in low and ("1 min" in low or "00:59" in low or "first min" in low)):
                    has_1m_ti = True

                evs = list(m.get("event", {}).values())
                if tp == "First10Minutes(00:00–09:59)Corners" or "first 10 minutes" in nm.lower() and "corners" in nm.lower() and "team" not in nm.lower():
                    for ev in evs:
                        if "under" in str(ev.get("name", "")).lower() and ev.get("base") == 1.5:
                            c10_u15 = ev.get("price")
                elif tp == "First10Minutes(00:00–09:59)Goals" or ("first 10 minutes" in nm.lower() and "goals" in nm.lower() and "team" not in nm.lower()):
                    for ev in evs:
                        if "under" in str(ev.get("name", "")).lower() and ev.get("base") == 0.5:
                            g10_u05 = ev.get("price")
                elif tp == "First10Minutes(00:00–09:59)YellowCards" or ("first 10 minutes" in nm.lower() and "yellow" in nm.lower()):
                    for ev in evs:
                        if "under" in str(ev.get("name", "")).lower() and ev.get("base") == 0.5:
                            yc10_u05 = ev.get("price")
                elif tp == "FoulsTotal":
                    fouls_line = len(evs)
                elif tp == "ThrowInsTotal":
                    ti_line = len(evs)

            results.append({
                "date_utc": g["date_utc"],
                "league": g["league"],
                "match": g["match"],
                "1m_FK": "YES" if has_1m_fk else "NO",
                "1m_TI": "YES" if has_1m_ti else "NO",
                "10m_C_U1.5": c10_u15,
                "10m_G_U0.5": g10_u05,
                "10m_YC_U0.5": yc10_u05,
                "Fouls_Mkt": bool(fouls_line),
                "TI_Mkt": bool(ti_line),
            })

        import pandas as pd
        rdf = pd.DataFrame(results)
        print(rdf.to_string(index=False))
        rdf.to_csv("gokabet_live_odds.csv", index=False)


if __name__ == "__main__":
    asyncio.run(main())
