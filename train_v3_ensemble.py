"""v3 Tuned Ensemble: Asymmetric Home/Away features + L1-only AutoGluon (no L2/L3 overfitting)
+ Compact Regularized Linear + Consensus Agreement Filter.

Evaluated on the EXACT same 381 Train (Aug-Oct) / 176 Test (Nov-Dec) split for
an honest head-to-head comparison against v1, v2, and AutoGluon L2/L3.
"""

from __future__ import annotations

import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from autogluon.tabular import TabularPredictor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

DATA_PATH = Path("whoscored_v2_dataset.csv")
SPLIT_DATE = "2026-11-01"
MODELS_DIR = Path("autogluon_v3_models")


def _ewma(vals: list[float], prior: float, alpha: float = 0.25, k: float = 4.0) -> float:
    if not vals:
        return prior
    est = prior
    for v in vals:
        est = alpha * v + (1.0 - alpha) * est
    n = len(vals)
    return (n * est + k * prior) / (n + k)


def _shrunk(vals: list[float], prior: float, k: float = 5.0) -> float:
    n = len(vals)
    return prior if n == 0 else (sum(vals) + k * prior) / (n + k)


def build_v3_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values("date_utc").reset_index(drop=True).copy()
    df["date_dt"] = pd.to_datetime(df["date_utc"], utc=True)

    team_hist: dict[str, list[dict]] = defaultdict(list)
    ref_hist: dict[str, list[dict]] = defaultdict(list)
    league_hist: dict[str, list[dict]] = defaultdict(list)

    rows = []
    for _, r in df.iterrows():
        lg = r["league"]
        ht = r["home_team"]
        at = r["away_team"]
        ref = r["referee"] if pd.notna(r["referee"]) else ""

        lh = league_hist[lg]
        lg_fk_u05 = _shrunk([x["fk_u05_1m"] for x in lh], 0.83, k=10)
        lg_ti_u05 = _shrunk([x["ti_u05_1m"] for x in lh], 0.51, k=10)
        lg_c_u15 = _shrunk([x["corners_u15_10m"] for x in lh], 0.78, k=10)
        lg_log_fk = _shrunk([x["log_fk_sec"] for x in lh], np.log1p(150.0), k=10)
        lg_log_ti = _shrunk([x["log_ti_sec"] for x in lh], np.log1p(60.0), k=10)
        lg_c10m = _shrunk([x["corners_10m"] for x in lh], 0.90, k=10)
        lg_fouls = _shrunk([x["tot_fouls"] for x in lh], 23.0, k=10)

        def tstats(team: str) -> dict:
            th = team_hist[team]
            return {
                "n": len(th),
                "log_fk": _ewma([x["log_fk_sec"] for x in th], lg_log_fk, alpha=0.22, k=5),
                "log_ti": _ewma([x["log_ti_sec"] for x in th], lg_log_ti, alpha=0.25, k=5),
                "ti_u05": _ewma([x["ti_u05_1m"] for x in th], lg_ti_u05, alpha=0.25, k=5),
                "fk_u05": _ewma([x["fk_u05_1m"] for x in th], lg_fk_u05, alpha=0.20, k=6),
                "c_u15": _ewma([x["corners_u15_10m"] for x in th], lg_c_u15, alpha=0.22, k=6),
                "ko_lb_20s": _shrunk([x["ko_lb_20s"] for x in th], 0.35, k=5),
                "wide_2m": _shrunk([x["wide_2m"] for x in th], 1.5, k=4),
                "lb_2m": _shrunk([x["lb_2m"] for x in th], 1.2, k=4),
                "lb_5m": _shrunk([x["lb_5m"] for x in th], 4.0, k=4),
                "duels_2m": _shrunk([x["duels_2m"] for x in th], 1.2, k=4),
                "aerials_5m": _shrunk([x["aerials_5m"] for x in th], 1.6, k=4),
                "passes_5m": _shrunk([x["passes_5m"] for x in th], 24.0, k=4),
                "lb_ratio": _shrunk([x["lb_ratio"] for x in th], 0.11, k=4),
                "fouls_for": _shrunk([x["fouls_for"] for x in th], lg_fouls / 2, k=4),
                "fouls_ag": _shrunk([x["fouls_ag"] for x in th], lg_fouls / 2, k=4),
                "aerials": _shrunk([x["aerials"] for x in th], 26.0, k=4),
                "tackles": _shrunk([x["tackles"] for x in th], 16.0, k=4),
                "c10m_for": _ewma([x["c10m_for"] for x in th], lg_c10m / 2, alpha=0.22, k=5),
                "c10m_ag": _ewma([x["c10m_ag"] for x in th], lg_c10m / 2, alpha=0.22, k=5),
                "f3_10m": _shrunk([x["f3_10m"] for x in th], 5.5, k=4),
                "box_10m": _shrunk([x["box_10m"] for x in th], 2.5, k=4),
                "crosses_10m": _shrunk([x["crosses_10m"] for x in th], 1.5, k=4),
                "blocked_10m": _shrunk([x["blocked_10m"] for x in th], 1.0, k=4),
                "clearances_10m": _shrunk([x["clearances_10m"] for x in th], 2.0, k=4),
                "f3_tot": _shrunk([x["f3_tot"] for x in th], 55.0, k=4),
                "passes_tot": _shrunk([x["passes_tot"] for x in th], 450.0, k=4),
            }

        hs = tstats(ht)
        as_ = tstats(at)
        rh = ref_hist[ref]
        ref_log_fk = _shrunk([x["log_fk_sec"] for x in rh], lg_log_fk, k=6)
        ref_fouls = _shrunk([x["tot_fouls"] for x in rh], lg_fouls, k=6)

        fk_sec = float(r["first_fk_sec"]) if pd.notna(r["first_fk_sec"]) else 150.0
        ti_sec = float(r["first_ti_sec"]) if pd.notna(r["first_ti_sec"]) else 60.0

        rows.append({
            "game_id": int(r["game_id"]),
            "date_dt": r["date_dt"],
            "league": lg,
            "min_games": min(hs["n"], as_["n"]),
            "is_pl": int(lg == "ENG-Premier League"),
            "is_laliga": int(lg == "ESP-La Liga"),
            "is_ligue1": int(lg == "FRA-Ligue 1"),
            "is_bundesliga": int(lg == "GER-Bundesliga"),
            "is_seriea": int(lg == "ITA-Serie A"),
            "lg_log_ti": lg_log_ti,
            "lg_log_fk": lg_log_fk,
            "lg_c10m": lg_c10m,
            # Asymmetric Throw-In features
            "h_log_ti": hs["log_ti"],
            "a_log_ti": as_["log_ti"],
            "sum_log_ti": hs["log_ti"] + as_["log_ti"],
            "min_log_ti": min(hs["log_ti"], as_["log_ti"]),
            "h_ti_u05": hs["ti_u05"],
            "a_ti_u05": as_["ti_u05"],
            "h_ko_lb_20s": hs["ko_lb_20s"],
            "a_ko_lb_20s": as_["ko_lb_20s"],
            "sum_ko_lb_20s": hs["ko_lb_20s"] + as_["ko_lb_20s"],
            "max_ko_lb_20s": max(hs["ko_lb_20s"], as_["ko_lb_20s"]),
            "h_lb_5m": hs["lb_5m"],
            "a_lb_5m": as_["lb_5m"],
            "sum_lb_5m": hs["lb_5m"] + as_["lb_5m"],
            "h_wide_2m": hs["wide_2m"],
            "a_wide_2m": as_["wide_2m"],
            "h_passes_5m": hs["passes_5m"],
            "a_passes_5m": as_["passes_5m"],
            "sum_aerials_5m": hs["aerials_5m"] + as_["aerials_5m"],
            # Asymmetric Free-Kick features
            "h_log_fk": hs["log_fk"],
            "a_log_fk": as_["log_fk"],
            "sum_log_fk": hs["log_fk"] + as_["log_fk"],
            "min_log_fk": min(hs["log_fk"], as_["log_fk"]),
            "h_fk_u05": hs["fk_u05"],
            "a_fk_u05": as_["fk_u05"],
            "h_fouls_for": hs["fouls_for"],
            "a_fouls_for": as_["fouls_for"],
            "sum_fouls_for": hs["fouls_for"] + as_["fouls_for"],
            "h_duels_2m": hs["duels_2m"],
            "a_duels_2m": as_["duels_2m"],
            "sum_aerials": hs["aerials"] + as_["aerials"],
            "sum_tackles": hs["tackles"] + as_["tackles"],
            "sum_lb_ratio": hs["lb_ratio"] + as_["lb_ratio"],
            "ref_log_fk": ref_log_fk,
            "ref_fouls": ref_fouls,
            # Asymmetric Corner features
            "h_c10m_for": hs["c10m_for"],
            "a_c10m_for": as_["c10m_for"],
            "h_c10m_ag": hs["c10m_ag"],
            "a_c10m_ag": as_["c10m_ag"],
            "h_f3_10m": hs["f3_10m"],
            "a_f3_10m": as_["f3_10m"],
            "sum_f3_10m": hs["f3_10m"] + as_["f3_10m"],
            "h_box_10m": hs["box_10m"],
            "a_box_10m": as_["box_10m"],
            "h_crosses_10m": hs["crosses_10m"],
            "a_crosses_10m": as_["crosses_10m"],
            "sum_blocked_10m": hs["blocked_10m"] + as_["blocked_10m"],
            "h_clearances_10m": hs["clearances_10m"],
            "a_clearances_10m": as_["clearances_10m"],
            "sum_f3_tot": hs["f3_tot"] + as_["f3_tot"],
            "dominance_gap": hs["f3_tot"] - as_["f3_tot"],
            "diff_passes": abs(hs["passes_tot"] - as_["passes_tot"]),
            # Targets
            "fk_u05_1m": int(r["fk_u05_1m"]),
            "ti_u05_1m": int(r["ti_u05_1m"]),
            "corners_u15_10m": int(r["corners_u15_10m"]),
        })

        # Update histories AFTER recording
        if r.get("_is_upcoming", 0) == 1:
            continue
        h_p = max(r["h_passes"], 1)
        a_p = max(r["a_passes"], 1)
        log_fk_v = float(np.log1p(min(fk_sec, 600.0)))
        log_ti_v = float(np.log1p(min(ti_sec, 300.0)))

        team_hist[ht].append({
            "log_fk_sec": log_fk_v, "log_ti_sec": log_ti_v,
            "fk_u05_1m": r["fk_u05_1m"], "ti_u05_1m": r["ti_u05_1m"], "corners_u15_10m": r["corners_u15_10m"],
            "ko_lb_20s": r["h_ko_lb_20s"], "wide_2m": r["h_wide_2m"], "lb_2m": r["h_lb_2m"],
            "lb_5m": r["h_longballs_5m"], "duels_2m": r["h_duels_2m"], "aerials_5m": r["h_aerials_5m"],
            "passes_5m": r["h_passes_5m"], "lb_ratio": r["h_longballs"] / h_p,
            "fouls_for": r["h_fouls"], "fouls_ag": r["a_fouls"], "aerials": r["h_aerials"], "tackles": r["h_tackles"],
            "c10m_for": r["h_corners_10m"], "c10m_ag": r["a_corners_10m"],
            "f3_10m": r["h_f3_10m"], "box_10m": r["h_box_10m"], "crosses_10m": r["h_crosses_10m"],
            "blocked_10m": r["h_blocked_10m"], "clearances_10m": r["h_clearances_10m"],
            "f3_tot": r["h_f3_tot"], "passes_tot": r["h_passes"],
        })
        team_hist[at].append({
            "log_fk_sec": log_fk_v, "log_ti_sec": log_ti_v,
            "fk_u05_1m": r["fk_u05_1m"], "ti_u05_1m": r["ti_u05_1m"], "corners_u15_10m": r["corners_u15_10m"],
            "ko_lb_20s": r["a_ko_lb_20s"], "wide_2m": r["a_wide_2m"], "lb_2m": r["a_lb_2m"],
            "lb_5m": r["a_longballs_5m"], "duels_2m": r["a_duels_2m"], "aerials_5m": r["a_aerials_5m"],
            "passes_5m": r["a_passes_5m"], "lb_ratio": r["a_longballs"] / a_p,
            "fouls_for": r["a_fouls"], "fouls_ag": r["h_fouls"], "aerials": r["a_aerials"], "tackles": r["a_tackles"],
            "c10m_for": r["a_corners_10m"], "c10m_ag": r["h_corners_10m"],
            "f3_10m": r["a_f3_10m"], "box_10m": r["a_box_10m"], "crosses_10m": r["a_crosses_10m"],
            "blocked_10m": r["a_blocked_10m"], "clearances_10m": r["a_clearances_10m"],
            "f3_tot": r["a_f3_tot"], "passes_tot": r["a_passes"],
        })
        if ref:
            ref_hist[ref].append({"log_fk_sec": log_fk_v, "tot_fouls": r["h_fouls"] + r["a_fouls"]})
        league_hist[lg].append({
            "fk_u05_1m": r["fk_u05_1m"], "ti_u05_1m": r["ti_u05_1m"], "corners_u15_10m": r["corners_u15_10m"],
            "log_fk_sec": log_fk_v, "log_ti_sec": log_ti_v, "corners_10m": r["corners_10m"],
            "tot_fouls": r["h_fouls"] + r["a_fouls"],
        })

    return pd.DataFrame(rows)


SPECS = [
    (
        "1. Throw-In Taken U0.5 (1m) [@1.72]",
        "ti_u05_1m",
        [
            "league", "is_seriea", "is_ligue1", "lg_log_ti",
            "h_log_ti", "a_log_ti", "sum_log_ti", "min_log_ti",
            "h_ti_u05", "a_ti_u05", "h_ko_lb_20s", "a_ko_lb_20s",
            "sum_ko_lb_20s", "max_ko_lb_20s", "h_lb_5m", "a_lb_5m",
            "h_wide_2m", "a_wide_2m", "h_passes_5m", "a_passes_5m", "sum_aerials_5m",
        ],
        ["is_seriea", "is_ligue1", "sum_ko_lb_20s", "sum_log_ti", "min_log_ti"],
        0.15,
        1.72,
    ),
    (
        "2. Free Kick Taken U0.5 (1m)",
        "fk_u05_1m",
        [
            "league", "is_pl", "is_laliga", "is_ligue1", "is_bundesliga", "is_seriea",
            "lg_log_fk", "h_log_fk", "a_log_fk", "sum_log_fk", "min_log_fk",
            "h_fk_u05", "a_fk_u05", "h_fouls_for", "a_fouls_for", "sum_fouls_for",
            "h_duels_2m", "a_duels_2m", "sum_aerials", "sum_tackles",
            "sum_lb_ratio", "ref_log_fk", "ref_fouls",
        ],
        [
            "is_pl", "is_laliga", "is_ligue1", "is_bundesliga", "is_seriea",
            "sum_log_fk", "min_log_fk", "sum_fouls_for", "sum_aerials", "ref_fouls", "ref_log_fk",
        ],
        0.05,
        None,
    ),
    (
        "3. Corners Taken U1.5 (10m)",
        "corners_u15_10m",
        [
            "league", "lg_c10m", "h_c10m_for", "a_c10m_for", "h_c10m_ag", "a_c10m_ag",
            "h_f3_10m", "a_f3_10m", "sum_f3_10m", "h_box_10m", "a_box_10m",
            "h_crosses_10m", "a_crosses_10m", "sum_blocked_10m",
            "h_clearances_10m", "a_clearances_10m", "sum_f3_tot", "dominance_gap", "diff_passes",
        ],
        ["sum_blocked_10m", "sum_f3_tot", "sum_f3_10m", "dominance_gap", "diff_passes"],
        0.05,
        None,
    ),
]


def report(name: str, y_te: np.ndarray, p: np.ndarray) -> None:
    p_c = np.clip(p, 1e-4, 1 - 1e-4)
    auc = roc_auc_score(y_te, p_c)
    brier = brier_score_loss(y_te, p_c)
    ll = log_loss(y_te, p_c)
    acc = accuracy_score(y_te, p_c >= 0.5) * 100
    order = np.argsort(-p_c)
    t20 = y_te[order[: max(1, int(0.20 * len(y_te)))]].mean() * 100
    t30 = y_te[order[: max(1, int(0.30 * len(y_te)))]].mean() * 100
    b20 = y_te[order[-max(1, int(0.20 * len(y_te))):]].mean() * 100
    print(f"  {name:26s} | AUC={auc:.3f} Acc={acc:5.1f}% Brier={brier:.4f} LL={ll:.4f} | T20={t20:5.1f}% T30={t30:5.1f}% B20={b20:5.1f}%", flush=True)


def main() -> None:
    raw = pd.read_csv(DATA_PATH)
    fdf = build_v3_features(raw)
    tr = fdf[(fdf["date_dt"] < pd.Timestamp(SPLIT_DATE, tz="UTC")) & (fdf["min_games"] >= 1)].copy()
    te = fdf[fdf["date_dt"] >= pd.Timestamp(SPLIT_DATE, tz="UTC")].copy()
    print(f"v3 L1-Only AutoGluon + Linear Consensus | Train={len(tr)} | Test={len(te)}", flush=True)

    for title, target, ag_cols, lin_cols, C_val, odds in SPECS:
        print("\n" + "=" * 96, flush=True)
        print(f"MARKET: {title}", flush=True)
        print("=" * 96, flush=True)

        y_tr = tr[target].values
        y_te = te[target].values

        # 1. Compact Regularized Linear
        lin = Pipeline([("sc", StandardScaler()), ("lr", LogisticRegression(C=C_val, max_iter=1000))])
        lin.fit(tr[lin_cols].values, y_tr)
        p_lin = lin.predict_proba(te[lin_cols].values)[:, 1]

        # 2. L1-only AutoGluon (num_stack_levels=0 prevents L2/L3 meta-overfitting on 381 rows)
        save_dir = MODELS_DIR / target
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
        p_ag = predictor.predict_proba(te[ag_cols])[1].values

        # Also extract ExtraTreesGini_BAG_L1 specifically if present
        lb = predictor.leaderboard(te[ag_cols + [target]], extra_metrics=["roc_auc", "accuracy"], silent=True)
        et_models = [m for m in lb["model"].tolist() if "ExtraTreesGini" in m]
        p_et = predictor.predict_proba(te[ag_cols], model=et_models[0])[1].values if et_models else p_ag

        # 3. Consensus blends
        p_blend = 0.5 * p_ag + 0.5 * p_lin
        p_et_lin = 0.5 * p_et + 0.5 * p_lin

        report("Compact Linear", y_te, p_lin)
        report(f"AG L1 ({predictor.model_best[:16]})", y_te, p_ag)
        if et_models:
            report("AG ExtraTreesGini L1", y_te, p_et)
        report("Blend (AG_L1 + Linear)", y_te, p_blend)
        report("Blend (ET_L1 + Linear)", y_te, p_et_lin)

        if odds is not None:
            print(f"\nThrow-In Backtest @ {odds:.2f} (BE={100/odds:.2f}%):", flush=True)
            for label, p_use in [("Blend (AG_L1 + Linear)", p_blend), ("Blend (ET_L1 + Linear)", p_et_lin)]:
                print(f"  -- {label} --", flush=True)
                for thr in [0.58, 0.60, 0.62, 0.65]:
                    sel = p_use >= thr
                    nb = int(sel.sum())
                    if nb < 5:
                        continue
                    w = int(y_te[sel].sum())
                    prof = w * (odds - 1.0) - (nb - w)
                    print(f"     p >= {thr:.2f}: {w:3d}/{nb:3d} ({w/nb*100:5.1f}%) | Profit: {prof:+6.2f}u | ROI: {prof/nb*100:+6.1f}%", flush=True)
            # Consensus Agreement Filter: BOTH Linear >= 0.60 AND ET_L1 >= 0.60
            agree = (p_lin >= 0.60) & (p_et >= 0.60)
            nb = int(agree.sum())
            if nb >= 5:
                w = int(y_te[agree].sum())
                prof = w * (odds - 1.0) - (nb - w)
                print(f"  -- CONSENSUS AGREE (Lin>=0.60 & ET_L1>=0.60): {w}/{nb} ({w/nb*100:.1f}%) | Profit: {prof:+.2f}u | ROI: {prof/nb*100:+.1f}%", flush=True)
        else:
            print("\nBlend (AG_L1 + Linear) Thresholds:", flush=True)
            for thr in [0.80, 0.83, 0.85, 0.87]:
                sel = p_blend >= thr
                nb = int(sel.sum())
                if nb < 5:
                    continue
                w = int(y_te[sel].sum())
                wr = w / nb
                print(f"  p >= {thr:.2f}: {w:3d}/{nb:3d} ({wr*100:5.1f}%) | Fair odds: {1/wr:.2f}", flush=True)


if __name__ == "__main__":
    main()
