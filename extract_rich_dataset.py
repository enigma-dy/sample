"""Extract rich match-level and early-window features from cached WhoScored event JSONs.

Reads whoscored_first_events.csv (for match metadata) and all cached WhoScored JSONs,
producing whoscored_rich_dataset.csv with targets & team/match stats for:
  1. Under 0.5 Free Kick in 1 min (fk_u05_1m & foul_u05_1m)
  2. Under 0.5 Throw-In in 1 min (ti_u05_1m)
  3. Under 1.5 Corners in 10 min (corners_u15_10m)
"""

from __future__ import annotations

import glob
import json
from pathlib import Path

import pandas as pd

EVENTS_ROOT = Path(r"C:\Users\ADEDIRE SOLOMON\soccerdata\data\WhoScored\events")
FK_QUALS = {"FreekickTaken", "DirectFreekick", "IndirectFreekickTaken"}
SHOT_TYPES = {"MissedShots", "SavedShot", "ShotOnPost", "Goal"}
OFFSIDE_TYPES = {"OffsidePass", "OffsideProvoked", "OffsideGiven"}


def _sec(ev: dict) -> int:
    return int(ev.get("minute") or 0) * 60 + int(ev.get("second") or 0)


def extract_one(json_path: Path, meta: dict) -> dict:
    with json_path.open(encoding="utf-8") as f:
        data = json.load(f)

    home_id = data["home"]["teamId"]
    away_id = data["away"]["teamId"]
    ref = data.get("referee") or {}
    events = data.get("events", [])

    # First-event timestamps (seconds)
    first_fk_sec = None
    first_foul_sec = None
    first_offside_sec = None
    first_ti_sec = None
    first_ti_out_sec = None
    first_corner_taken_sec = None
    first_corner_awarded_sec = None
    first_shot_sec = None

    # Early window counts (total & per-team)
    # 0-60s (strictly < 60s = minute 0, 00:00..00:59)
    fk_1m = foul_1m = ti_1m = 0
    # 0-5m (< 300s) and 0-10m (< 600s)
    h_corners_10m = a_corners_10m = 0
    h_corners_awarded_10m = a_corners_awarded_10m = 0
    h_fouls_5m = a_fouls_5m = 0
    h_fouls_10m = a_fouls_10m = 0
    h_ti_5m = a_ti_5m = 0
    h_ti_10m = a_ti_10m = 0
    h_shots_10m = a_shots_10m = 0
    h_longballs_5m = a_longballs_5m = 0
    h_passes_5m = a_passes_5m = 0
    h_tackles_5m = a_tackles_5m = 0
    h_aerials_5m = a_aerials_5m = 0

    # Full-match team totals (for rolling team style features!)
    h_fouls = a_fouls = 0
    h_fks = a_fks = 0
    h_ti = a_ti = 0
    h_corners = a_corners = 0
    h_shots = a_shots = 0
    h_passes = a_passes = 0
    h_longballs = a_longballs = 0
    h_crosses = a_crosses = 0
    h_tackles = a_tackles = 0
    h_aerials = a_aerials = 0
    h_clearances = a_clearances = 0
    h_cards = a_cards = 0
    h_offsides = a_offsides = 0
    h_goals = a_goals = 0

    # Kickoff team (first pass at 00:00)
    kickoff_home = None

    for idx, ev in enumerate(events):
        period = ev.get("period", {}).get("displayName", "")
        if period not in ("FirstHalf", "SecondHalf"):
            continue
        is_first_half = period == "FirstHalf"
        s = _sec(ev)
        etype = ev.get("type", {}).get("displayName", "")
        outcome = ev.get("outcomeType", {}).get("displayName", "")
        quals = {q["type"]["displayName"] for q in ev.get("qualifiers", []) if isinstance(q, dict)}
        tid = ev.get("teamId")
        is_home = tid == home_id
        is_away = tid == away_id

        if kickoff_home is None and is_first_half and etype == "Pass" and s <= 5:
            kickoff_home = int(is_home)

        is_fk = bool(quals & FK_QUALS)
        is_ti = "ThrowIn" in quals
        is_corner_taken = "CornerTaken" in quals
        is_corner_awarded = etype == "CornerAwarded" and outcome == "Successful"
        is_shot = etype in SHOT_TYPES
        is_foul = etype == "Foul"
        is_longball = "Longball" in quals
        is_cross = "Cross" in quals

        if is_fk:
            if is_home:
                h_fks += 1
            elif is_away:
                a_fks += 1
            if is_first_half:
                if first_fk_sec is None:
                    first_fk_sec = s
                if s < 60:
                    fk_1m += 1

        if is_foul:
            if is_home:
                h_fouls += 1
            elif is_away:
                a_fouls += 1
            if is_first_half:
                if first_foul_sec is None:
                    first_foul_sec = s
                if s < 60:
                    foul_1m += 1
                if s < 300:
                    if is_home:
                        h_fouls_5m += 1
                    elif is_away:
                        a_fouls_5m += 1
                if s < 600:
                    if is_home:
                        h_fouls_10m += 1
                    elif is_away:
                        a_fouls_10m += 1

        if etype in OFFSIDE_TYPES:
            if etype == "OffsidePass":
                if is_home:
                    h_offsides += 1
                elif is_away:
                    a_offsides += 1
            if is_first_half and first_offside_sec is None:
                first_offside_sec = s

        if is_ti:
            if is_home:
                h_ti += 1
            elif is_away:
                a_ti += 1
            if is_first_half:
                if first_ti_sec is None:
                    first_ti_sec = s
                    if idx > 0:
                        first_ti_out_sec = _sec(events[idx - 1])
                if s < 60:
                    ti_1m += 1
                if s < 300:
                    if is_home:
                        h_ti_5m += 1
                    elif is_away:
                        a_ti_5m += 1
                if s < 600:
                    if is_home:
                        h_ti_10m += 1
                    elif is_away:
                        a_ti_10m += 1

        if is_corner_taken:
            if is_home:
                h_corners += 1
            elif is_away:
                a_corners += 1
            if is_first_half:
                if first_corner_taken_sec is None:
                    first_corner_taken_sec = s
                if s < 600:
                    if is_home:
                        h_corners_10m += 1
                    elif is_away:
                        a_corners_10m += 1

        if is_corner_awarded and is_first_half:
            if first_corner_awarded_sec is None:
                first_corner_awarded_sec = s
            if s < 600:
                if is_home:
                    h_corners_awarded_10m += 1
                elif is_away:
                    a_corners_awarded_10m += 1

        if is_shot:
            if is_home:
                h_shots += 1
            elif is_away:
                a_shots += 1
            if etype == "Goal":
                if is_home:
                    h_goals += 1
                elif is_away:
                    a_goals += 1
            if is_first_half:
                if first_shot_sec is None:
                    first_shot_sec = s
                if s < 600:
                    if is_home:
                        h_shots_10m += 1
                    elif is_away:
                        a_shots_10m += 1

        if etype == "Pass":
            if is_home:
                h_passes += 1
            elif is_away:
                a_passes += 1
            if is_longball:
                if is_home:
                    h_longballs += 1
                elif is_away:
                    a_longballs += 1
            if is_cross:
                if is_home:
                    h_crosses += 1
                elif is_away:
                    a_crosses += 1
            if is_first_half and s < 300:
                if is_home:
                    h_passes_5m += 1
                    if is_longball:
                        h_longballs_5m += 1
                elif is_away:
                    a_passes_5m += 1
                    if is_longball:
                        a_longballs_5m += 1

        if etype == "Tackle":
            if is_home:
                h_tackles += 1
            elif is_away:
                a_tackles += 1
            if is_first_half and s < 300:
                if is_home:
                    h_tackles_5m += 1
                elif is_away:
                    a_tackles_5m += 1

        if etype == "Aerial":
            if is_home:
                h_aerials += 1
            elif is_away:
                a_aerials += 1
            if is_first_half and s < 300:
                if is_home:
                    h_aerials_5m += 1
                elif is_away:
                    a_aerials_5m += 1

        if etype == "Clearance":
            if is_home:
                h_clearances += 1
            elif is_away:
                a_clearances += 1

        if etype == "Card":
            if is_home:
                h_cards += 1
            elif is_away:
                a_cards += 1

    corners_10m = h_corners_10m + a_corners_10m
    corners_awarded_10m = h_corners_awarded_10m + a_corners_awarded_10m

    return {
        "league": meta["league"],
        "season": meta["season"],
        "date_utc": meta["date_utc"],
        "game_id": int(meta["game_id"]),
        "home_team": meta["home_team"],
        "away_team": meta["away_team"],
        "referee": ref.get("name", ""),
        "referee_id": ref.get("officialId"),
        "venue": data.get("venueName", ""),
        # Targets
        "first_fk_sec": first_fk_sec,
        "fk_u05_1m": int(fk_1m == 0),
        "first_foul_sec": first_foul_sec,
        "foul_u05_1m": int(foul_1m == 0),
        "first_offside_sec": first_offside_sec,
        "first_ti_sec": first_ti_sec,
        "first_ti_out_sec": first_ti_out_sec,
        "ti_u05_1m": int(ti_1m == 0),
        "first_corner_taken_sec": first_corner_taken_sec,
        "first_corner_awarded_sec": first_corner_awarded_sec,
        "corners_10m": corners_10m,
        "corners_awarded_10m": corners_awarded_10m,
        "corners_u15_10m": int(corners_10m <= 1),
        "corners_awarded_u15_10m": int(corners_awarded_10m <= 1),
        "first_shot_sec": first_shot_sec,
        # Early-window team stats (for rolling features)
        "h_corners_10m": h_corners_10m,
        "a_corners_10m": a_corners_10m,
        "h_fouls_5m": h_fouls_5m,
        "a_fouls_5m": a_fouls_5m,
        "h_fouls_10m": h_fouls_10m,
        "a_fouls_10m": a_fouls_10m,
        "h_ti_5m": h_ti_5m,
        "a_ti_5m": a_ti_5m,
        "h_ti_10m": h_ti_10m,
        "a_ti_10m": a_ti_10m,
        "h_shots_10m": h_shots_10m,
        "a_shots_10m": a_shots_10m,
        "h_passes_5m": h_passes_5m,
        "a_passes_5m": a_passes_5m,
        "h_longballs_5m": h_longballs_5m,
        "a_longballs_5m": a_longballs_5m,
        "h_tackles_5m": h_tackles_5m,
        "a_tackles_5m": a_tackles_5m,
        "h_aerials_5m": h_aerials_5m,
        "a_aerials_5m": a_aerials_5m,
        # Full-match team stats (for rolling style features)
        "h_fouls": h_fouls,
        "a_fouls": a_fouls,
        "h_fks": h_fks,
        "a_fks": a_fks,
        "h_ti": h_ti,
        "a_ti": a_ti,
        "h_corners": h_corners,
        "a_corners": a_corners,
        "h_shots": h_shots,
        "a_shots": a_shots,
        "h_passes": h_passes,
        "a_passes": a_passes,
        "h_longballs": h_longballs,
        "a_longballs": a_longballs,
        "h_crosses": h_crosses,
        "a_crosses": a_crosses,
        "h_tackles": h_tackles,
        "a_tackles": a_tackles,
        "h_aerials": h_aerials,
        "a_aerials": a_aerials,
        "h_clearances": h_clearances,
        "a_clearances": a_clearances,
        "h_cards": h_cards,
        "a_cards": a_cards,
        "h_offsides": h_offsides,
        "a_offsides": a_offsides,
        "h_goals": h_goals,
        "a_goals": a_goals,
        "kickoff_home": kickoff_home,
    }


def main() -> None:
    base = pd.read_csv("whoscored_first_events.csv")
    files = {
        int(Path(p).stem): Path(p)
        for p in glob.glob(str(EVENTS_ROOT / "**" / "*.json"), recursive=True)
    }

    rows = []
    for _, r in base.iterrows():
        gid = int(r["game_id"])
        p = files.get(gid)
        if p is None:
            continue
        rows.append(extract_one(p, r.to_dict()))

    df = pd.DataFrame(rows).sort_values("date_utc").reset_index(drop=True)
    out = Path("whoscored_rich_dataset.csv")
    df.to_csv(out, index=False)

    print(f"Extracted {len(df)} matches -> {out}")
    print("\nOverall target base rates:")
    print(f"  1. FK Taken U0.5 (1m)        : {df['fk_u05_1m'].mean()*100:.2f}% ({df['fk_u05_1m'].sum()}/{len(df)})")
    print(f"     Foul Blown U0.5 (1m)      : {df['foul_u05_1m'].mean()*100:.2f}% ({df['foul_u05_1m'].sum()}/{len(df)})")
    print(f"  2. Throw-In Taken U0.5 (1m)  : {df['ti_u05_1m'].mean()*100:.2f}% ({df['ti_u05_1m'].sum()}/{len(df)})  [break-even @1.72 = 58.14%]")
    print(f"  3. Corners Taken U1.5 (10m)  : {df['corners_u15_10m'].mean()*100:.2f}% ({df['corners_u15_10m'].sum()}/{len(df)})")
    print(f"     Corners Awarded U1.5 (10m): {df['corners_awarded_u15_10m'].mean()*100:.2f}% ({df['corners_awarded_u15_10m'].sum()}/{len(df)})")

    print("\nBy league:")
    g = df.groupby("league").agg(
        n=("game_id", "count"),
        fk_u05_1m=("fk_u05_1m", lambda s: f"{s.mean()*100:.1f}%"),
        foul_u05_1m=("foul_u05_1m", lambda s: f"{s.mean()*100:.1f}%"),
        ti_u05_1m=("ti_u05_1m", lambda s: f"{s.mean()*100:.1f}%"),
        c_u15_10m=("corners_u15_10m", lambda s: f"{s.mean()*100:.1f}%"),
        ca_u15_10m=("corners_awarded_u15_10m", lambda s: f"{s.mean()*100:.1f}%"),
    )
    print(g.to_string())


if __name__ == "__main__":
    main()
