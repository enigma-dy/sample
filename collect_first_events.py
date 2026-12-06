"""Resumable collector for first free-kick, foul, offside, and throw-in times via soccerdata.WhoScored.

Uses soccerdata's built-in local cache so interrupted runs resume cleanly without
re-downloading matches, and saves extracted rows incrementally to CSV.
"""

from __future__ import annotations

import argparse
import glob
import json
import time
from pathlib import Path

import pandas as pd
import soccerdata as sd

TOP5_LEAGUES = [
    "ENG-Premier League",
    "ESP-La Liga",
    "FRA-Ligue 1",
    "GER-Bundesliga",
    "ITA-Serie A",
]

FK_QUALS = {"FreekickTaken", "DirectFreekick", "IndirectFreekickTaken"}
OFFSIDE_TYPES = {"OffsidePass", "OffsideProvoked", "OffsideGiven"}


def _fmt_time(minute: int | None, second: int | None) -> tuple[str, int]:
    m = int(minute or 0)
    s = int(second or 0)
    return f"{m:02d}:{s:02d}", m * 60 + s


def extract_match_first_events(json_path: Path, meta: dict) -> dict:
    with json_path.open(encoding="utf-8") as f:
        data = json.load(f)

    home_id = data["home"]["teamId"]
    away_id = data["away"]["teamId"]
    teams = {
        home_id: data["home"]["name"],
        away_id: data["away"]["name"],
    }
    players = {int(k): v for k, v in data.get("playerIdNameDictionary", {}).items()}
    ref = data.get("referee") or {}
    events = data.get("events", [])

    first_fk = None
    first_foul = None
    first_offside = None
    first_throwin = None

    home_fouls = 0
    away_fouls = 0
    home_fks = 0
    away_fks = 0

    for idx, ev in enumerate(events):
        etype = ev.get("type", {}).get("displayName", "")
        quals = [q["type"]["displayName"] for q in ev.get("qualifiers", []) if isinstance(q, dict)]
        t_str, t_sec = _fmt_time(ev.get("minute"), ev.get("second"))
        tid = ev.get("teamId")
        team = teams.get(tid, "")
        player = players.get(ev.get("playerId"), "")

        is_fk = any(q in FK_QUALS for q in quals)
        if is_fk:
            if tid == home_id:
                home_fks += 1
            elif tid == away_id:
                away_fks += 1
            if first_fk is None:
                matched = [q for q in quals if q in FK_QUALS]
                first_fk = (t_str, t_sec, team, player, f"{etype} ({','.join(matched)})")

        if etype == "Foul":
            if tid == home_id:
                home_fouls += 1
            elif tid == away_id:
                away_fouls += 1
            if first_foul is None:
                first_foul = (t_str, t_sec, team, player)

        if first_offside is None and etype in OFFSIDE_TYPES:
            first_offside = (t_str, t_sec)

        if first_throwin is None and "ThrowIn" in quals:
            prev = events[idx - 1] if idx > 0 else None
            prev_t = _fmt_time(prev.get("minute"), prev.get("second"))[0] if prev else ""
            prev_type = prev.get("type", {}).get("displayName", "") if prev else ""
            first_throwin = (t_str, t_sec, team, player, f"{prev_t} ({prev_type})" if prev else "")

    fk_sec = first_fk[1] if first_fk else None
    foul_sec = first_foul[1] if first_foul else None
    offside_sec = first_offside[1] if first_offside else None

    return {
        "league": meta["league"],
        "season": meta["season"],
        "date_utc": str(meta["date"]),
        "game_id": int(meta["game_id"]),
        "home_team": meta["home_team"],
        "away_team": meta["away_team"],
        "referee": ref.get("name", ""),
        "referee_id": ref.get("officialId"),
        "venue": data.get("venueName", ""),
        "first_fk_time": first_fk[0] if first_fk else "",
        "first_fk_sec": fk_sec,
        "fk_u05_1m": int(fk_sec >= 60) if fk_sec is not None else None,
        "first_fk_team": first_fk[2] if first_fk else "",
        "first_fk_player": first_fk[3] if first_fk else "",
        "first_fk_type": first_fk[4] if first_fk else "",
        "first_foul_time": first_foul[0] if first_foul else "",
        "first_foul_sec": foul_sec,
        "foul_u05_1m": int(foul_sec >= 60) if foul_sec is not None else None,
        "first_offside_time": first_offside[0] if first_offside else "",
        "first_offside_sec": offside_sec,
        "first_throwin_time": first_throwin[0] if first_throwin else "",
        "first_throwin_sec": first_throwin[1] if first_throwin else None,
        "first_throwin_team": first_throwin[2] if first_throwin else "",
        "first_throwin_player": first_throwin[3] if first_throwin else "",
        "first_throwin_prev": first_throwin[4] if first_throwin else "",
        "home_fouls": home_fouls,
        "away_fouls": away_fouls,
        "home_fks": home_fks,
        "away_fks": away_fks,
    }


def find_cached_event_file(data_dir: Path, game_id: int) -> Path | None:
    pattern = str(data_dir / "events" / "**" / f"{game_id}.json")
    matches = glob.glob(pattern, recursive=True)
    return Path(matches[0]) if matches else None


def save_csv(existing_df: pd.DataFrame, new_rows: list[dict], out_path: Path) -> pd.DataFrame:
    if not new_rows:
        return existing_df
    combined = pd.concat([existing_df, pd.DataFrame(new_rows)], ignore_index=True)
    combined = combined.drop_duplicates(subset=["game_id"], keep="last")
    combined = combined.sort_values("date_utc", ascending=False)
    combined.to_csv(out_path, index=False)
    return combined


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect first free-kick & throw-in times from WhoScored.")
    parser.add_argument("--seasons", nargs="+", default=["2627"], help="Seasons to include (e.g. 2627 2526)")
    parser.add_argument("--leagues", nargs="+", default=TOP5_LEAGUES, help="WhoScored league names")
    parser.add_argument("--start-date", default=None, help="Filter matches on/after YYYY-MM-DD")
    parser.add_argument("--end-date", default=None, help="Filter matches on/before YYYY-MM-DD")
    parser.add_argument("--limit", type=int, default=0, help="Max new matches to fetch in this run (0 = no limit)")
    parser.add_argument("--cached-only", action="store_true", help="Only parse already-cached event JSONs")
    parser.add_argument("--rebuild-csv", action="store_true", help="Re-parse already-recorded cached matches too")
    parser.add_argument("--delay", type=float, default=2.0, help="Extra sleep (seconds) between batches")
    parser.add_argument("--batch-size", type=int, default=10, help="Fetch & save CSV every N matches")
    parser.add_argument("--out", default="whoscored_first_events.csv", help="Output CSV path")
    parser.add_argument("--proxy", default=None, help="Optional proxy string supported by soccerdata")
    args = parser.parse_args()

    out_path = Path(args.out)
    if out_path.exists() and not args.rebuild_csv:
        existing_df = pd.read_csv(out_path)
        done_ids = set(existing_df["game_id"].astype(int))
    else:
        existing_df = pd.DataFrame()
        done_ids = set()

    ws = sd.WhoScored(
        leagues=args.leagues,
        seasons=args.seasons,
        proxy=args.proxy,
        headless=True,
    )
    data_dir = Path(ws.data_dir)
    sched = ws.read_schedule(force_cache=True).reset_index()
    sched = sched[sched["status"] == 6].copy()
    sched["date_dt"] = pd.to_datetime(sched["date"], utc=True, errors="coerce")
    sched = sched.sort_values("date_dt", ascending=False)

    if args.start_date:
        sched = sched[sched["date_dt"] >= pd.Timestamp(args.start_date, tz="UTC")]
    if args.end_date:
        sched = sched[sched["date_dt"] < pd.Timestamp(args.end_date, tz="UTC") + pd.Timedelta(days=1)]

    # Split into already-cached vs uncached
    meta_by_id: dict[int, dict] = {}
    cached_pending: list[int] = []
    uncached_pending: list[int] = []

    for _, row in sched.iterrows():
        gid = int(row["game_id"])
        if gid in done_ids:
            continue
        meta_by_id[gid] = {
            "league": row["league"],
            "season": row["season"],
            "date": row["date"],
            "game_id": gid,
            "home_team": row["home_team"],
            "away_team": row["away_team"],
        }
        if find_cached_event_file(data_dir, gid) is not None:
            cached_pending.append(gid)
        else:
            uncached_pending.append(gid)

    print(
        f"Completed matches in filter: {len(sched)} | Already in CSV: {len(done_ids)} | "
        f"Cached pending: {len(cached_pending)} | Uncached pending: {len(uncached_pending)}",
        flush=True,
    )

    # First parse any already-cached matches immediately
    if cached_pending:
        rows = [
            extract_match_first_events(find_cached_event_file(data_dir, gid), meta_by_id[gid])
            for gid in cached_pending
        ]
        existing_df = save_csv(existing_df, rows, out_path)
        print(f"Parsed {len(rows)} cached matches -> {len(existing_df)} total rows in {out_path}", flush=True)

    if args.cached_only:
        return

    if args.limit and args.limit > 0:
        uncached_pending = uncached_pending[: args.limit]

    fetched_total = 0
    for i in range(0, len(uncached_pending), args.batch_size):
        batch_ids = uncached_pending[i : i + args.batch_size]
        print(
            f"[Batch {i // args.batch_size + 1}] Fetching {len(batch_ids)} matches "
            f"({i + 1}-{i + len(batch_ids)} of {len(uncached_pending)})...",
            flush=True,
        )
        try:
            ws.read_events(match_id=batch_ids, force_cache=True, on_error="skip")
        except Exception as exc:
            print(f"[WARN] Batch error: {exc}", flush=True)

        batch_rows = []
        for gid in batch_ids:
            cf = find_cached_event_file(data_dir, gid)
            if cf is not None:
                batch_rows.append(extract_match_first_events(cf, meta_by_id[gid]))
                fetched_total += 1

        existing_df = save_csv(existing_df, batch_rows, out_path)
        if not existing_df.empty and "fk_u05_1m" in existing_df.columns:
            fk_rate = existing_df["fk_u05_1m"].mean() * 100
            foul_rate = existing_df["foul_u05_1m"].mean() * 100
            print(
                f"Saved {len(existing_df)} rows to {out_path} | "
                f"FK Under 0.5 (1m): {fk_rate:.1f}% | Foul Under 0.5 (1m): {foul_rate:.1f}%",
                flush=True,
            )

        if args.delay > 0 and (i + args.batch_size) < len(uncached_pending):
            time.sleep(args.delay)

    print(f"Done. Total rows in {out_path}: {len(existing_df)} (newly fetched: {fetched_total})", flush=True)


if __name__ == "__main__":
    main()
