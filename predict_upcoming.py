"""Train on all 607 completed 2026-27 matches and predict upcoming fixtures
for:
  1. Free Kick Taken Under 0.5 (1 min)
  2. Throw-In Taken Under 0.5 (1 min)  [EV & pick @ 1.72 odds]
  3. Corners Taken Under 1.5 (10 min)
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from train_early_events import DATA_PATH, MARKETS, build_rolling_features

MATCHES_DIR = Path(r"C:\Users\ADEDIRE SOLOMON\soccerdata\data\WhoScored\matches")
LEAGUE_PREFIXES = [
    "ENG-Premier League",
    "ESP-La Liga",
    "FRA-Ligue 1",
    "GER-Bundesliga",
    "ITA-Serie A",
]


def load_upcoming_fixtures(start_date: str, end_date: str) -> pd.DataFrame:
    rows = []
    seen = set()
    for lg in LEAGUE_PREFIXES:
        for fp in glob.glob(str(MATCHES_DIR / f"{lg}_2627_*.json")):
            with open(fp, encoding="utf-8") as f:
                d = json.load(f)
            for t in d.get("tournaments", []):
                for m in t.get("matches", []):
                    mid = int(m["id"])
                    if mid in seen:
                        continue
                    seen.add(mid)
                    if m.get("status") == 6:
                        continue
                    dt = pd.to_datetime(m.get("startTimeUtc"), utc=True, errors="coerce")
                    if pd.isna(dt):
                        continue
                    if pd.Timestamp(start_date, tz="UTC") <= dt < pd.Timestamp(end_date, tz="UTC") + pd.Timedelta(days=1):
                        rows.append({
                            "league": lg,
                            "season": "2627",
                            "date_utc": str(dt),
                            "game_id": mid,
                            "home_team": m["homeTeamName"],
                            "away_team": m["awayTeamName"],
                            "referee": "",
                        })
    return pd.DataFrame(rows).sort_values("date_utc").reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict upcoming matches using 2026-27 trained models.")
    parser.add_argument("--start-date", default="2026-12-03", help="Start date YYYY-MM-DD (UTC)")
    parser.add_argument("--end-date", default="2026-12-07", help="End date YYYY-MM-DD (UTC)")
    parser.add_argument("--ti-odds", type=float, default=1.72, help="Odds for Throw-In U0.5 (1m)")
    parser.add_argument("--out", default="upcoming_predictions.csv", help="Output CSV path")
    args = parser.parse_args()

    hist = pd.read_csv(DATA_PATH)
    upcoming = load_upcoming_fixtures(args.start_date, args.end_date)
    if upcoming.empty:
        print(f"No upcoming fixtures found between {args.start_date} and {args.end_date}.")
        return

    # Score upcoming fixtures against the frozen 607-match history
    # (_is_upcoming=1 prevents dummy rows from updating team/league histories)
    dummy_cols = [c for c in hist.columns if c not in upcoming.columns]
    up_pad = upcoming.copy()
    for c in dummy_cols:
        up_pad[c] = 0
    up_pad = up_pad[hist.columns]

    hist_f = hist.copy()
    hist_f["_is_upcoming"] = 0
    up_pad["_is_upcoming"] = 1

    combined = pd.concat([hist_f, up_pad], ignore_index=True)
    fdf = build_rolling_features(combined)

    n_hist = len(hist)
    train_df = fdf.iloc[:n_hist]
    train_df = train_df[train_df["min_games"] >= 1].copy()
    pred_df = fdf.iloc[n_hist:].copy().reset_index(drop=True)
    # Re-align upcoming metadata to pred_df's exact game_id order
    upcoming = upcoming.set_index("game_id").loc[pred_df["game_id"].values].reset_index()

    # 1. Free Kick Taken U0.5 (1m): LogReg (C=0.05)
    fk_cols = MARKETS[0][2]
    m_fk = Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(C=0.05, max_iter=1000))])
    m_fk.fit(train_df[fk_cols].values, train_df["fk_u05_1m"].values)
    p_fk = m_fk.predict_proba(pred_df[fk_cols].values)[:, 1]

    # 2. Throw-In Taken U0.5 (1m): 50/50 Compact LogReg + RandomForest (d=3)
    ti_compact_cols = ["is_seriea", "is_ligue1", "sum_lb_5m", "sum_aerials_5m"]
    ti_full_cols = MARKETS[2][2]
    m_ti_lr = Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(C=0.2, max_iter=1000))])
    m_ti_rf = RandomForestClassifier(n_estimators=400, max_depth=3, min_samples_leaf=15, random_state=42)
    m_ti_lr.fit(train_df[ti_compact_cols].values, train_df["ti_u05_1m"].values)
    m_ti_rf.fit(train_df[ti_full_cols].values, train_df["ti_u05_1m"].values)
    p_ti = 0.5 * m_ti_lr.predict_proba(pred_df[ti_compact_cols].values)[:, 1] + 0.5 * m_ti_rf.predict_proba(pred_df[ti_full_cols].values)[:, 1]

    # 3. Corners Taken U1.5 (10m): HistGB (d=2)
    c_cols = MARKETS[3][2]
    m_c = HistGradientBoostingClassifier(
        max_depth=2, max_iter=80, learning_rate=0.04, min_samples_leaf=20, l2_regularization=5.0, random_state=42
    )
    m_c.fit(train_df[c_cols].values, train_df["corners_u15_10m"].values)
    p_c = m_c.predict_proba(pred_df[c_cols].values)[:, 1]

    out_df = pd.DataFrame({
        "date_utc": upcoming["date_utc"].str.slice(0, 16),
        "league": upcoming["league"],
        "match": upcoming["home_team"] + " vs " + upcoming["away_team"],
        "fk_u05_1m_prob": np.round(p_fk * 100, 1),
        "fk_fair_odds": np.round(1.0 / np.clip(p_fk, 1e-4, 1.0), 2),
        "ti_u05_1m_prob": np.round(p_ti * 100, 1),
        "ti_ev_172_pct": np.round((p_ti * args.ti_odds - 1.0) * 100, 1),
        "ti_pick": np.where(p_ti >= 0.60, "BET U0.5", np.where(p_ti <= 0.44, "LEAN O0.5", "PASS")),
        "c_u15_10m_prob": np.round(p_c * 100, 1),
    })

    out_df.to_csv(args.out, index=False)
    print(f"Trained on {len(train_df)} completed 2026-27 matches. Scored {len(out_df)} upcoming fixtures ({args.start_date} to {args.end_date}).")
    print(f"Saved -> {args.out}\n")

    print("=== TOP THROW-IN U0.5 (1m) PICKS @ 1.72 (p >= 60%) ===")
    ti_bets = out_df[out_df["ti_pick"] == "BET U0.5"].sort_values("ti_u05_1m_prob", ascending=False)
    if ti_bets.empty:
        print("None in this date window.")
    else:
        print(ti_bets[["date_utc", "league", "match", "ti_u05_1m_prob", "ti_ev_172_pct"]].to_string(index=False))

    print("\n=== TOP FREE KICK U0.5 (1m) PICKS (p >= 86%) ===")
    fk_top = out_df[out_df["fk_u05_1m_prob"] >= 86.0].sort_values("fk_u05_1m_prob", ascending=False)
    if fk_top.empty:
        print("None >= 86% in this date window.")
    else:
        print(fk_top[["date_utc", "league", "match", "fk_u05_1m_prob", "fk_fair_odds"]].to_string(index=False))

    print("\n=== ALL UPCOMING FIXTURES ===")
    print(out_df.to_string(index=False))


if __name__ == "__main__":
    main()
