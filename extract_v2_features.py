"""Extract v2 micro-tactical features from the 607 cached WhoScored JSONs:
  - Kickoff longball (0-20s) & early touchline/wide passes (0-2m, y<15 or y>85)
  - Early duels (tackles + aerials + fouls in 0-2m and 0-5m)
  - Final-third entries (endX >= 70), crosses, blocked shots, box touches in 0-10m
  - Continuous first-event times (first_fk_sec, first_foul_sec, first_ti_sec, first_corner_sec)
"""

from __future__ import annotations

import glob
import json
from pathlib import Path

import pandas as pd

EVENTS_ROOT = Path(r"C:\Users\ADEDIRE SOLOMON\soccerdata\data\WhoScored\events")
FK_QUALS = {"FreekickTaken", "DirectFreekick", "IndirectFreekickTaken"}
SHOT_TYPES = {"MissedShots", "SavedShot", "ShotOnPost", "Goal"}


def _sec(ev: dict) -> int:
    return int(ev.get("minute") or 0) * 60 + int(ev.get("second") or 0)


def extract_v2_one(json_path: Path) -> dict:
    with json_path.open(encoding="utf-8") as f:
        data = json.load(f)

    home_id = data["home"]["teamId"]
    away_id = data["away"]["teamId"]
    events = data.get("events", [])

    # 0-20s kickoff directness
    h_ko_lb_20s = a_ko_lb_20s = 0
    # 0-2m (< 120s) wide/touchline passes & duels
    h_wide_2m = a_wide_2m = 0
    h_passes_2m = a_passes_2m = 0
    h_lb_2m = a_lb_2m = 0
    h_duels_2m = a_duels_2m = 0
    h_fouls_2m = a_fouls_2m = 0
    h_ti_2m = a_ti_2m = 0

    # 0-10m (< 600s) corner-driving features
    h_f3_10m = a_f3_10m = 0           # passes ending in final third (endX >= 70)
    h_box_10m = a_box_10m = 0         # events inside/into opponent box (x>=83 or endX>=83, 21<=y<=79)
    h_crosses_10m = a_crosses_10m = 0
    h_blocked_10m = a_blocked_10m = 0 # blocked shots/passes in final third
    h_clearances_10m = a_clearances_10m = 0

    # Full match wide/final-third profile
    h_f3_tot = a_f3_tot = 0
    h_wide_tot = a_wide_tot = 0
    h_blocked_tot = a_blocked_tot = 0

    for ev in events:
        period = ev.get("period", {}).get("displayName", "")
        if period not in ("FirstHalf", "SecondHalf"):
            continue
        is_fh = period == "FirstHalf"
        s = _sec(ev)
        etype = ev.get("type", {}).get("displayName", "")
        quals = {q["type"]["displayName"] for q in ev.get("qualifiers", []) if isinstance(q, dict)}
        tid = ev.get("teamId")
        is_h = tid == home_id
        is_a = tid == away_id
        if not (is_h or is_a):
            continue

        x = float(ev.get("x") or 0.0)
        y = float(ev.get("y") or 50.0)
        end_x = float(ev.get("endX") or x)
        end_y = float(ev.get("endY") or y)

        is_lb = "Longball" in quals
        is_cross = "Cross" in quals
        is_ti = "ThrowIn" in quals
        is_wide_end = (end_y <= 15.0) or (end_y >= 85.0)
        is_f3_end = end_x >= 70.0
        is_box = (end_x >= 83.0 and 21.0 <= end_y <= 79.0) or (x >= 83.0 and 21.0 <= y <= 79.0)

        if etype == "Pass":
            if is_f3_end:
                if is_h:
                    h_f3_tot += 1
                else:
                    a_f3_tot += 1
            if is_wide_end:
                if is_h:
                    h_wide_tot += 1
                else:
                    a_wide_tot += 1

        if etype == "BlockedPass" or (etype == "SavedShot" and "Blocked" in quals):
            if is_h:
                h_blocked_tot += 1
            else:
                a_blocked_tot += 1

        if is_fh:
            if s < 20 and etype == "Pass" and is_lb:
                if is_h:
                    h_ko_lb_20s = 1
                else:
                    a_ko_lb_20s = 1

            if s < 120:
                if etype == "Pass":
                    if is_h:
                        h_passes_2m += 1
                        if is_wide_end:
                            h_wide_2m += 1
                        if is_lb:
                            h_lb_2m += 1
                    else:
                        a_passes_2m += 1
                        if is_wide_end:
                            a_wide_2m += 1
                        if is_lb:
                            a_lb_2m += 1
                if is_ti:
                    if is_h:
                        h_ti_2m += 1
                    else:
                        a_ti_2m += 1
                if etype in ("Tackle", "Aerial", "Dispossessed", "Challenge"):
                    if is_h:
                        h_duels_2m += 1
                    else:
                        a_duels_2m += 1
                if etype == "Foul":
                    if is_h:
                        h_fouls_2m += 1
                    else:
                        a_fouls_2m += 1

            if s < 600:
                if etype == "Pass" and is_f3_end:
                    if is_h:
                        h_f3_10m += 1
                    else:
                        a_f3_10m += 1
                if is_box and etype in ({"Pass", "BallTouch", "TakeOn"} | SHOT_TYPES):
                    if is_h:
                        h_box_10m += 1
                    else:
                        a_box_10m += 1
                if etype == "Pass" and is_cross:
                    if is_h:
                        h_crosses_10m += 1
                    else:
                        a_crosses_10m += 1
                if etype == "BlockedPass" or (etype in SHOT_TYPES and "Blocked" in quals):
                    if is_h:
                        h_blocked_10m += 1
                    else:
                        a_blocked_10m += 1
                if etype == "Clearance":
                    if is_h:
                        h_clearances_10m += 1
                    else:
                        a_clearances_10m += 1

    return {
        "game_id": int(json_path.stem),
        "h_ko_lb_20s": h_ko_lb_20s,
        "a_ko_lb_20s": a_ko_lb_20s,
        "h_wide_2m": h_wide_2m,
        "a_wide_2m": a_wide_2m,
        "h_passes_2m": h_passes_2m,
        "a_passes_2m": a_passes_2m,
        "h_lb_2m": h_lb_2m,
        "a_lb_2m": a_lb_2m,
        "h_duels_2m": h_duels_2m,
        "a_duels_2m": a_duels_2m,
        "h_fouls_2m": h_fouls_2m,
        "a_fouls_2m": a_fouls_2m,
        "h_ti_2m": h_ti_2m,
        "a_ti_2m": a_ti_2m,
        "h_f3_10m": h_f3_10m,
        "a_f3_10m": a_f3_10m,
        "h_box_10m": h_box_10m,
        "a_box_10m": a_box_10m,
        "h_crosses_10m": h_crosses_10m,
        "a_crosses_10m": a_crosses_10m,
        "h_blocked_10m": h_blocked_10m,
        "a_blocked_10m": a_blocked_10m,
        "h_clearances_10m": h_clearances_10m,
        "a_clearances_10m": a_clearances_10m,
        "h_f3_tot": h_f3_tot,
        "a_f3_tot": a_f3_tot,
        "h_wide_tot": h_wide_tot,
        "a_wide_tot": a_wide_tot,
        "h_blocked_tot": h_blocked_tot,
        "a_blocked_tot": a_blocked_tot,
    }


def main() -> None:
    base = pd.read_csv("whoscored_rich_dataset.csv")
    files = {
        int(Path(p).stem): Path(p)
        for p in glob.glob(str(EVENTS_ROOT / "**" / "*.json"), recursive=True)
    }
    extra = [extract_v2_one(files[int(gid)]) for gid in base["game_id"] if int(gid) in files]
    edf = pd.DataFrame(extra)
    merged = base.merge(edf, on="game_id", how="inner")
    merged.to_csv("whoscored_v2_dataset.csv", index=False)
    print(f"Saved {len(merged)} rows x {len(merged.columns)} cols -> whoscored_v2_dataset.csv")


if __name__ == "__main__":
    main()
