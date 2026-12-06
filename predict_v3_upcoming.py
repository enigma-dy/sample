"""Train final v3 L1-only AutoGluon + Linear Consensus models on ALL 2026-27
completed matches and score upcoming fixtures (2026-12-03 to 2026-12-07).
"""

from __future__ import annotations

import argparse
import glob
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from autogluon.tabular import TabularPredictor
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from train_v3_ensemble import DATA_PATH, SPECS, build_v3_features

MATCHES_DIR = Path(r"C:\Users\ADEDIRE SOLOMON\soccerdata\data\WhoScored\matches")
LEAGUE_PREFIXES = [
    "ENG-Premier League",
    "ESP-La Liga",
    "FRA-Ligue 1",
    "GER-Bundesliga",
    "ITA-Serie A",
]
PROD_MODELS_DIR = Path("autogluon_v3_prod")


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
    parser = argparse.ArgumentParser(description="Predict upcoming matches using v3 L1 AutoGluon + Linear Consensus.")
    parser.add_argument("--start-date", default="2026-12-03")
    parser.add_argument("--end-date", default="2026-12-07")
    parser.add_argument("--ti-odds", type=float, default=1.72)
    parser.add_argument("--out", default="upcoming_v3_predictions.csv")
    args = parser.parse_args()

    hist = pd.read_csv(DATA_PATH)
    upcoming = load_upcoming_fixtures(args.start_date, args.end_date)
    if upcoming.empty:
        print(f"No upcoming fixtures found between {args.start_date} and {args.end_date}.")
        return

    dummy_cols = [c for c in hist.columns if c not in upcoming.columns]
    up_pad = upcoming.copy()
    for c in dummy_cols:
        up_pad[c] = 0
    up_pad = up_pad[hist.columns]

    hist_f = hist.copy()
    hist_f["_is_upcoming"] = 0
    up_pad["_is_upcoming"] = 1

    combined = pd.concat([hist_f, up_pad], ignore_index=True)
    fdf = build_v3_features(combined)

    n_hist = len(hist)
    tr = fdf.iloc[:n_hist]
    tr = tr[tr["min_games"] >= 1].copy()
    pr = fdf.iloc[n_hist:].copy().reset_index(drop=True)
    upcoming = upcoming.set_index("game_id").loc[pr["game_id"].values].reset_index()

    preds = {}
    for _, target, ag_cols, lin_cols, C_val, _ in SPECS:
        y_tr = tr[target].values
        lin = Pipeline([("sc", StandardScaler()), ("lr", LogisticRegression(C=C_val, max_iter=1000))])
        lin.fit(tr[lin_cols].values, y_tr)
        p_lin = lin.predict_proba(pr[lin_cols].values)[:, 1]

        save_dir = PROD_MODELS_DIR / target
        if save_dir.exists():
            shutil.rmtree(save_dir)
        predictor = TabularPredictor(
            label=target,
            problem_type="binary",
            eval_metric="log_loss",
            path=str(save_dir),
            verbosity=0,
        )
        predictor.fit(
            train_data=tr[ag_cols + [target]],
            presets="good_quality",
            time_limit=45,
            num_bag_folds=5,
            num_stack_levels=0,
            excluded_model_types=["KNN", "NN_TORCH", "FASTAI"],
        )
        p_ag = predictor.predict_proba(pr[ag_cols])[1].values
        et_models = [m for m in predictor.model_names() if "ExtraTreesGini" in m]
        p_et = predictor.predict_proba(pr[ag_cols], model=et_models[0])[1].values if et_models else p_ag

        preds[target] = {
            "lin": p_lin,
            "ag": p_ag,
            "et": p_et,
            "blend": 0.5 * p_ag + 0.5 * p_lin,
            "et_lin": 0.5 * p_et + 0.5 * p_lin,
        }

    p_ti = preds["ti_u05_1m"]["blend"]
    p_ti_etlin = preds["ti_u05_1m"]["et_lin"]
    ti_agree = (preds["ti_u05_1m"]["lin"] >= 0.60) & (preds["ti_u05_1m"]["et"] >= 0.60)
    p_fk = preds["fk_u05_1m"]["blend"]
    p_c = preds["corners_u15_10m"]["blend"]

    ti_signal = np.where(
        ti_agree,
        "STRONG U0.5 (AGREE)",
        np.where(p_ti >= 0.60, "BET U0.5", np.where(p_ti <= 0.42, "LEAN O0.5", "PASS")),
    )

    out_df = pd.DataFrame({
        "date_utc": upcoming["date_utc"].str.slice(0, 16),
        "league": upcoming["league"],
        "match": upcoming["home_team"] + " vs " + upcoming["away_team"],
        "ti_u05_prob": np.round(p_ti * 100, 1),
        "ti_etlin_prob": np.round(p_ti_etlin * 100, 1),
        "ti_ev_172": np.round((p_ti * args.ti_odds - 1.0) * 100, 1),
        "ti_signal": ti_signal,
        "fk_u05_prob": np.round(p_fk * 100, 1),
        "fk_fair": np.round(1.0 / np.clip(p_fk, 1e-4, 1.0), 2),
        "c_u15_10m_prob": np.round(p_c * 100, 1),
    })

    out_df.to_csv(args.out, index=False)
    print(f"Trained v3 production models on {len(tr)} completed 2026-27 matches. Scored {len(out_df)} fixtures -> {args.out}\n", flush=True)

    print("=== 1. TOP THROW-IN U0.5 (1m) PICKS @ 1.72 (STRONG AGREE & BET U0.5) ===", flush=True)
    ti_picks = out_df[out_df["ti_signal"].isin(["STRONG U0.5 (AGREE)", "BET U0.5"])].sort_values("ti_u05_prob", ascending=False)
    print(ti_picks[["date_utc", "league", "match", "ti_u05_prob", "ti_etlin_prob", "ti_ev_172", "ti_signal"]].to_string(index=False), flush=True)

    print("\n=== 1b. TOP THROW-IN OVER 0.5 (1m) LEANS (Lowest U0.5 prob <= 42%) ===", flush=True)
    ti_over = out_df[out_df["ti_signal"] == "LEAN O0.5"].sort_values("ti_u05_prob", ascending=True)
    print(ti_over[["date_utc", "league", "match", "ti_u05_prob", "ti_signal"]].to_string(index=False), flush=True)

    print("\n=== 2. TOP FREE KICK U0.5 (1m) PICKS (p >= 86%) ===", flush=True)
    fk_top = out_df[out_df["fk_u05_prob"] >= 86.0].sort_values("fk_u05_prob", ascending=False)
    print(fk_top[["date_utc", "league", "match", "fk_u05_prob", "fk_fair"]].to_string(index=False), flush=True)

    print("\n=== 3. HIGH-SELECTIVITY CORNERS U1.5 (10m) LEANS (p >= 83%) ===", flush=True)
    c_top = out_df[out_df["c_u15_10m_prob"] >= 83.0].sort_values("c_u15_10m_prob", ascending=False)
    print(c_top[["date_utc", "league", "match", "c_u15_10m_prob"]].to_string(index=False), flush=True)

    print("\n=== TODAY'S FIXTURE (2026-12-03) ===", flush=True)
    print(out_df[out_df["date_utc"].str.startswith("2026-12-03")].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
