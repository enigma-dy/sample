"""Train & evaluate AutoGluon Tabular multi-model ensembles (LightGBM, CatBoost,
XGBoost, RandomForest, ExtraTrees, Linear, WeightedEnsemble) on:
  1. Free Kick Taken U0.5 (1m)
  2. Throw-In Taken U0.5 (1m) [@1.72 odds]
  3. Corners Taken U1.5 (10m)

Strictly leak-free chronological features & exact same Aug-Oct train (381) /
Nov-Dec test (176) split as v1 & v2 for honest head-to-head comparison.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from autogluon.tabular import TabularPredictor
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

from train_v2_models import DATA_PATH, SPLIT_DATE, build_v2_features

MODELS_DIR = Path("autogluon_models")

MARKET_SPECS = [
    (
        "1. Free Kick Taken U0.5 (1m)",
        "fk_u05_1m",
        [
            "league", "lg_log_fk", "sum_log_fk", "sum_log_foul", "sum_fk_u05",
            "sum_foul_u05", "sum_ko_lb_20s", "sum_duels_2m", "sum_fouls_2m",
            "sum_lb_2m", "sum_aerials_5m", "sum_lb_ratio", "sum_fouls_for",
            "sum_fouls_ag", "sum_aerials", "sum_tackles", "ref_log_fk", "ref_fouls",
        ],
        None,
    ),
    (
        "2. Throw-In Taken U0.5 (1m) [@1.72]",
        "ti_u05_1m",
        [
            "league", "is_seriea", "is_ligue1", "lg_log_ti", "sum_log_ti",
            "sum_ti_u05", "sum_ko_lb_20s", "sum_wide_2m", "sum_wide_ratio_2m",
            "sum_lb_2m", "sum_duels_2m", "sum_ti_2m", "sum_lb_5m",
            "sum_aerials_5m", "sum_passes_5m", "sum_lb_ratio",
            "sum_wide_tot_ratio", "sum_ti_tot",
        ],
        1.72,
    ),
    (
        "3. Corners Taken U1.5 (10m)",
        "corners_u15_10m",
        [
            "league", "lg_c10m", "sum_c_u15", "exp_c10m_matchup",
            "exp_corners_matchup", "sum_f3_10m", "sum_box_10m",
            "sum_crosses_10m", "sum_blocked_10m", "sum_clearances_10m",
            "sum_shots_10m", "sum_f3_tot", "sum_crosses_tot",
            "sum_blocked_tot", "diff_passes", "h_att_vs_a_def",
        ],
        None,
    ),
]


def main() -> None:
    raw = pd.read_csv(DATA_PATH)
    fdf = build_v2_features(raw)

    train_df = fdf[(fdf["date_dt"] < pd.Timestamp(SPLIT_DATE, tz="UTC")) & (fdf["min_games"] >= 1)].copy()
    test_df = fdf[fdf["date_dt"] >= pd.Timestamp(SPLIT_DATE, tz="UTC")].copy()

    print(f"AutoGluon Evaluation on EXACT same split: Train={len(train_df)} | Test={len(test_df)}", flush=True)

    for title, target, cols, odds in MARKET_SPECS:
        print("\n" + "=" * 90, flush=True)
        print(f"MARKET: {title}", flush=True)
        print("=" * 90, flush=True)

        save_dir = MODELS_DIR / target
        if save_dir.exists():
            shutil.rmtree(save_dir)

        tr_data = train_df[cols + [target]].copy()
        te_data = test_df[cols + [target]].copy()
        y_te = te_data[target].values

        predictor = TabularPredictor(
            label=target,
            problem_type="binary",
            eval_metric="log_loss",
            path=str(save_dir),
            verbosity=1,
        )
        predictor.fit(
            train_data=tr_data,
            presets="good_quality",
            time_limit=75,
            num_bag_folds=5,
            num_stack_levels=1,
            excluded_model_types=["KNN", "NN_TORCH", "FASTAI"],
        )

        lb = predictor.leaderboard(te_data, extra_metrics=["roc_auc", "accuracy"], silent=True)
        print("\nAutoGluon Test Leaderboard (top 8 models):", flush=True)
        show_cols = [c for c in ["model", "score_test", "roc_auc", "accuracy", "score_val"] if c in lb.columns]
        print(lb[show_cols].head(8).to_string(index=False), flush=True)

        p_te = predictor.predict_proba(te_data)[1].values
        auc = roc_auc_score(y_te, p_te)
        brier = brier_score_loss(y_te, p_te)
        ll = log_loss(y_te, np.clip(p_te, 1e-4, 1 - 1e-4))
        order = np.argsort(-p_te)
        t20 = y_te[order[: max(1, int(0.20 * len(y_te)))]].mean() * 100
        t30 = y_te[order[: max(1, int(0.30 * len(y_te)))]].mean() * 100
        t35 = y_te[order[: max(1, int(0.35 * len(y_te)))]].mean() * 100
        b20 = y_te[order[-max(1, int(0.20 * len(y_te))):]].mean() * 100

        print(
            f"\nAutoGluon Best Ensemble ({predictor.model_best}) on TEST:\n"
            f"  AUC={auc:.3f} | Brier={brier:.4f} | LogLoss={ll:.4f}\n"
            f"  Top 20%: {t20:.1f}% | Top 30%: {t30:.1f}% | Top 35%: {t35:.1f}% | Bot 20%: {b20:.1f}%",
            flush=True,
        )

        if odds is not None:
            print(f"\nBacktest @ {odds:.2f} odds (BE={100/odds:.2f}%):", flush=True)
            for thr in [0.55, 0.58, 0.60, 0.62, 0.65]:
                sel = p_te >= thr
                nb = int(sel.sum())
                if nb < 5:
                    continue
                w = int(y_te[sel].sum())
                prof = w * (odds - 1.0) - (nb - w)
                print(f"  p >= {thr:.2f}: {w:3d}/{nb:3d} ({w/nb*100:5.1f}%) | Profit: {prof:+6.2f}u | ROI: {prof/nb*100:+6.1f}%", flush=True)
        else:
            print("\nTest Thresholds:", flush=True)
            for thr in [0.78, 0.80, 0.83, 0.85, 0.88]:
                sel = p_te >= thr
                nb = int(sel.sum())
                if nb < 5:
                    continue
                w = int(y_te[sel].sum())
                wr = w / nb
                print(f"  p >= {thr:.2f}: {w:3d}/{nb:3d} ({wr*100:5.1f}%) | Fair odds: {1/wr:.2f}", flush=True)


if __name__ == "__main__":
    main()
