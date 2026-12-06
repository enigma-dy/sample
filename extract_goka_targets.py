"""Extract Gokabet BetConstruct pre-match targets from all 607 cached WhoScored JSONs:
  - goals_u05_10m   (First 10 Minutes 00:00-09:59 Goals Under 0.5)
  - yellows_u05_10m (First 10 Minutes 00:00-09:59 Yellow Cards Under 0.5)
  - corners_u15_10m (First 10 Minutes 00:00-09:59 Corners Under 1.5 -- already in v2)
  - tot_fouls, tot_ti, tot_goalkicks
"""

from __future__ import annotations

import glob
import json
from pathlib import Path

import pandas as pd

EVENTS_ROOT = Path(r"C:\Users\ADEDIRE SOLOMON\soccerdata\data\WhoScored\events")


def _sec(ev: dict) -> int:
    return int(ev.get("minute") or 0) * 60 + int(ev.get("second") or 0)


def extract_one(json_path: Path) -> dict:
    with json_path.open(encoding="utf-8") as f:
        data = json.load(f)

    goals_10m = 0
    yellows_10m = 0
    tot_yellows = 0
    tot_goalkicks = 0

    for ev in data.get("events", []):
        period = ev.get("period", {}).get("displayName", "")
        if period not in ("FirstHalf", "SecondHalf"):
            continue
        is_fh = period == "FirstHalf"
        s = _sec(ev)
        etype = ev.get("type", {}).get("displayName", "")
        quals = {q["type"]["displayName"] for q in ev.get("qualifiers", []) if isinstance(q, dict)}

        if etype == "Goal" and is_fh and s < 600:
            goals_10m += 1
        if etype == "Card" and ("Yellow" in quals or "SecondYellow" in quals):
            tot_yellows += 1
            if is_fh and s < 600:
                yellows_10m += 1
        if "GoalKick" in quals:
            tot_goalkicks += 1

    return {
        "game_id": int(json_path.stem),
        "goals_10m": goals_10m,
        "goals_u05_10m": int(goals_10m == 0),
        "yellows_10m": yellows_10m,
        "yellows_u05_10m": int(yellows_10m == 0),
        "tot_yellows": tot_yellows,
        "tot_goalkicks": tot_goalkicks,
    }


def main() -> None:
    base = pd.read_csv("whoscored_v2_dataset.csv")
    files = {
        int(Path(p).stem): Path(p)
        for p in glob.glob(str(EVENTS_ROOT / "**" / "*.json"), recursive=True)
    }
    extra = [extract_one(files[int(gid)]) for gid in base["game_id"] if int(gid) in files]
    merged = base.merge(pd.DataFrame(extra), on="game_id", how="inner")
    merged.to_csv("whoscored_goka_dataset.csv", index=False)

    print(f"Saved {len(merged)} matches -> whoscored_goka_dataset.csv")
    print(f"  10m Goals U0.5       : {merged['goals_u05_10m'].mean()*100:.2f}% (fair odds {1/merged['goals_u05_10m'].mean():.3f})")
    print(f"  10m Yellow Cards U0.5: {merged['yellows_u05_10m'].mean()*100:.2f}% (fair odds {1/merged['yellows_u05_10m'].mean():.3f})")
    print(f"  10m Corners U1.5     : {merged['corners_u15_10m'].mean()*100:.2f}% (fair odds {1/merged['corners_u15_10m'].mean():.3f})")
    print("\nBy league:")
    g = merged.groupby("league").agg(
        n=("game_id", "count"),
        g10_u05=("goals_u05_10m", lambda s: f"{s.mean()*100:.1f}%"),
        yc10_u05=("yellows_u05_10m", lambda s: f"{s.mean()*100:.1f}%"),
        c10_u15=("corners_u15_10m", lambda s: f"{s.mean()*100:.1f}%"),
    )
    print(g.to_string())


if __name__ == "__main__":
    main()
