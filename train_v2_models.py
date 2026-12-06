"""v2 Model Improvement & Honest Head-to-Head Comparison vs v1.

Key improvements tested (strictly zero leakage, tuned ONLY on Train TimeSeriesSplit CV):
  1. Micro-tactical 0-20s kickoff longballs, 0-2m touchline/wide passes & duels,
     and 0-10m final-third / box / cross / blocked-shot pressure.
  2. Continuous time-to-event (Survival) modeling: regress log(first_event_sec)
     with Ridge and map to P(T >= 60) via residual normal CDF (much higher
     statistical efficiency than binary 0/1 on ~380 rows).
  3. Poisson intensity modeling for Corners U1.5 (10m): regress expected 10m
     corner rate lambda with PoissonRegressor -> analytical P(X <= 1) = (1+lam)*e^-lam.
  4. Walk-forward CV feature selection & regularization tuning (strictly on Train),
     evaluated once on the exact same 176 unseen Nov-Dec 2026 test matches as v1.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression, PoissonRegressor, Ridge
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

DATA_PATH = Path("whoscored_v2_dataset.csv")
SPLIT_DATE = "2026-11-01"


def _ewma(vals: list[float], prior: float, alpha: float = 0.25, k: float = 4.0) -> float:
    if not vals:
        return prior
    est = prior
    for v in vals:
        est = alpha * v + (1.0 - alpha) * est
    n = len(vals)
    # Blend with prior when n is small
    return (n * est + k * prior) / (n + k)


def _shrunk(vals: list[float], prior: float, k: float = 5.0) -> float:
    n = len(vals)
    return prior if n == 0 else (sum(vals) + k * prior) / (n + k)


def build_v2_features(df: pd.DataFrame) -> pd.DataFrame:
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
        lg_foul_u05 = _shrunk([x["foul_u05_1m"] for x in lh], 0.78, k=10)
        lg_ti_u05 = _shrunk([x["ti_u05_1m"] for x in lh], 0.51, k=10)
        lg_c_u15 = _shrunk([x["corners_u15_10m"] for x in lh], 0.78, k=10)
        lg_log_fk = _shrunk([x["log_fk_sec"] for x in lh], np.log1p(150.0), k=10)
        lg_log_foul = _shrunk([x["log_foul_sec"] for x in lh], np.log1p(140.0), k=10)
        lg_log_ti = _shrunk([x["log_ti_sec"] for x in lh], np.log1p(60.0), k=10)
        lg_c10m = _shrunk([x["corners_10m"] for x in lh], 0.90, k=10)
        lg_fouls = _shrunk([x["tot_fouls"] for x in lh], 23.0, k=10)
        lg_corners = _shrunk([x["tot_corners"] for x in lh], 9.8, k=10)

        def tstats(team: str) -> dict:
            th = team_hist[team]
            return {
                "n": len(th),
                # Continuous survival & EWMA
                "log_fk": _ewma([x["log_fk_sec"] for x in th], lg_log_fk, alpha=0.22, k=5),
                "log_foul": _ewma([x["log_foul_sec"] for x in th], lg_log_foul, alpha=0.22, k=5),
                "log_ti": _ewma([x["log_ti_sec"] for x in th], lg_log_ti, alpha=0.25, k=5),
                "ti_u05": _ewma([x["ti_u05_1m"] for x in th], lg_ti_u05, alpha=0.25, k=5),
                "fk_u05": _ewma([x["fk_u05_1m"] for x in th], lg_fk_u05, alpha=0.20, k=6),
                "foul_u05": _ewma([x["foul_u05_1m"] for x in th], lg_foul_u05, alpha=0.20, k=6),
                "c_u15": _ewma([x["corners_u15_10m"] for x in th], lg_c_u15, alpha=0.22, k=6),
                # Kickoff & 0-2m micro-tactics
                "ko_lb_20s": _shrunk([x["ko_lb_20s"] for x in th], 0.35, k=5),
                "wide_2m": _shrunk([x["wide_2m"] for x in th], 1.5, k=4),
                "wide_ratio_2m": _shrunk([x["wide_ratio_2m"] for x in th], 0.20, k=5),
                "lb_2m": _shrunk([x["lb_2m"] for x in th], 1.2, k=4),
                "duels_2m": _shrunk([x["duels_2m"] for x in th], 1.2, k=4),
                "fouls_2m": _shrunk([x["fouls_2m"] for x in th], 0.4, k=5),
                "ti_2m": _shrunk([x["ti_2m"] for x in th], 0.7, k=5),
                # 0-5m & full-match style
                "lb_5m": _shrunk([x["lb_5m"] for x in th], 4.0, k=4),
                "aerials_5m": _shrunk([x["aerials_5m"] for x in th], 1.6, k=4),
                "passes_5m": _shrunk([x["passes_5m"] for x in th], 24.0, k=4),
                "lb_ratio": _shrunk([x["lb_ratio"] for x in th], 0.11, k=4),
                "wide_tot_ratio": _shrunk([x["wide_tot_ratio"] for x in th], 0.18, k=4),
                "fouls_for": _shrunk([x["fouls_for"] for x in th], lg_fouls / 2, k=4),
                "fouls_ag": _shrunk([x["fouls_ag"] for x in th], lg_fouls / 2, k=4),
                "aerials": _shrunk([x["aerials"] for x in th], 26.0, k=4),
                "tackles": _shrunk([x["tackles"] for x in th], 16.0, k=4),
                "ti_tot": _shrunk([x["ti_for"] + x["ti_ag"] for x in th], 36.0, k=4),
                # 0-10m & full-match corner drivers
                "c10m_for": _ewma([x["c10m_for"] for x in th], lg_c10m / 2, alpha=0.22, k=5),
                "c10m_ag": _ewma([x["c10m_ag"] for x in th], lg_c10m / 2, alpha=0.22, k=5),
                "corners_for": _shrunk([x["corners_for"] for x in th], lg_corners / 2, k=4),
                "corners_ag": _shrunk([x["corners_ag"] for x in th], lg_corners / 2, k=4),
                "f3_10m": _shrunk([x["f3_10m"] for x in th], 5.5, k=4),
                "box_10m": _shrunk([x["box_10m"] for x in th], 2.5, k=4),
                "crosses_10m": _shrunk([x["crosses_10m"] for x in th], 1.5, k=4),
                "blocked_10m": _shrunk([x["blocked_10m"] for x in th], 1.0, k=4),
                "clearances_10m": _shrunk([x["clearances_10m"] for x in th], 2.0, k=4),
                "shots_10m": _shrunk([x["shots_10m"] for x in th], 1.1, k=4),
                "f3_tot": _shrunk([x["f3_tot"] for x in th], 55.0, k=4),
                "crosses_tot": _shrunk([x["crosses_tot"] for x in th], 16.0, k=4),
                "blocked_tot": _shrunk([x["blocked_tot"] for x in th], 10.0, k=4),
                "passes_tot": _shrunk([x["passes_tot"] for x in th], 450.0, k=4),
            }

        hs = tstats(ht)
        as_ = tstats(at)

        rh = ref_hist[ref]
        ref_log_fk = _shrunk([x["log_fk_sec"] for x in rh], lg_log_fk, k=6)
        ref_log_foul = _shrunk([x["log_foul_sec"] for x in rh], lg_log_foul, k=6)
        ref_fouls = _shrunk([x["tot_fouls"] for x in rh], lg_fouls, k=6)

        # Continuous targets (clipped for stable regression)
        fk_sec = float(r["first_fk_sec"]) if pd.notna(r["first_fk_sec"]) else 150.0
        foul_sec = float(r["first_foul_sec"]) if pd.notna(r["first_foul_sec"]) else 140.0
        ti_sec = float(r["first_ti_sec"]) if pd.notna(r["first_ti_sec"]) else 60.0

        rows.append({
            "game_id": int(r["game_id"]),
            "date_dt": r["date_dt"],
            "league": lg,
            "min_games": min(hs["n"], as_["n"]),
            # League dummies & priors
            "is_pl": int(lg == "ENG-Premier League"),
            "is_laliga": int(lg == "ESP-La Liga"),
            "is_ligue1": int(lg == "FRA-Ligue 1"),
            "is_bundesliga": int(lg == "GER-Bundesliga"),
            "is_seriea": int(lg == "ITA-Serie A"),
            "lg_log_fk": lg_log_fk,
            "lg_log_foul": lg_log_foul,
            "lg_log_ti": lg_log_ti,
            "lg_c10m": lg_c10m,
            # Survival / continuous features
            "sum_log_fk": hs["log_fk"] + as_["log_fk"],
            "sum_log_foul": hs["log_foul"] + as_["log_foul"],
            "sum_log_ti": hs["log_ti"] + as_["log_ti"],
            "sum_ti_u05": hs["ti_u05"] + as_["ti_u05"],
            "sum_fk_u05": hs["fk_u05"] + as_["fk_u05"],
            "sum_foul_u05": hs["foul_u05"] + as_["foul_u05"],
            "sum_c_u15": hs["c_u15"] + as_["c_u15"],
            # Kickoff & 0-2m features
            "sum_ko_lb_20s": hs["ko_lb_20s"] + as_["ko_lb_20s"],
            "sum_wide_2m": hs["wide_2m"] + as_["wide_2m"],
            "sum_wide_ratio_2m": hs["wide_ratio_2m"] + as_["wide_ratio_2m"],
            "sum_lb_2m": hs["lb_2m"] + as_["lb_2m"],
            "sum_duels_2m": hs["duels_2m"] + as_["duels_2m"],
            "sum_fouls_2m": hs["fouls_2m"] + as_["fouls_2m"],
            "sum_ti_2m": hs["ti_2m"] + as_["ti_2m"],
            # Style features
            "sum_lb_5m": hs["lb_5m"] + as_["lb_5m"],
            "sum_aerials_5m": hs["aerials_5m"] + as_["aerials_5m"],
            "sum_passes_5m": hs["passes_5m"] + as_["passes_5m"],
            "sum_lb_ratio": hs["lb_ratio"] + as_["lb_ratio"],
            "sum_wide_tot_ratio": hs["wide_tot_ratio"] + as_["wide_tot_ratio"],
            "sum_fouls_for": hs["fouls_for"] + as_["fouls_for"],
            "sum_fouls_ag": hs["fouls_ag"] + as_["fouls_ag"],
            "sum_aerials": hs["aerials"] + as_["aerials"],
            "sum_tackles": hs["tackles"] + as_["tackles"],
            "sum_ti_tot": hs["ti_tot"] + as_["ti_tot"],
            # Ref features
            "ref_log_fk": ref_log_fk,
            "ref_log_foul": ref_log_foul,
            "ref_fouls": ref_fouls,
            # Corner-specific & asymmetric matchup features
            "exp_c10m_matchup": (hs["c10m_for"] + as_["c10m_ag"] + as_["c10m_for"] + hs["c10m_ag"]) / 2.0,
            "exp_corners_matchup": (hs["corners_for"] + as_["corners_ag"] + as_["corners_for"] + hs["corners_ag"]) / 2.0,
            "sum_f3_10m": hs["f3_10m"] + as_["f3_10m"],
            "sum_box_10m": hs["box_10m"] + as_["box_10m"],
            "sum_crosses_10m": hs["crosses_10m"] + as_["crosses_10m"],
            "sum_blocked_10m": hs["blocked_10m"] + as_["blocked_10m"],
            "sum_clearances_10m": hs["clearances_10m"] + as_["clearances_10m"],
            "sum_shots_10m": hs["shots_10m"] + as_["shots_10m"],
            "sum_f3_tot": hs["f3_tot"] + as_["f3_tot"],
            "sum_crosses_tot": hs["crosses_tot"] + as_["crosses_tot"],
            "sum_blocked_tot": hs["blocked_tot"] + as_["blocked_tot"],
            "diff_passes": abs(hs["passes_tot"] - as_["passes_tot"]),
            "h_att_vs_a_def": hs["f3_10m"] * as_["clearances_10m"] + as_["f3_10m"] * hs["clearances_10m"],
            # Targets (binary + continuous)
            "fk_u05_1m": int(r["fk_u05_1m"]),
            "foul_u05_1m": int(r["foul_u05_1m"]),
            "ti_u05_1m": int(r["ti_u05_1m"]),
            "corners_u15_10m": int(r["corners_u15_10m"]),
            "corners_10m": int(r["corners_10m"]),
            "log_fk_sec": float(np.log1p(min(fk_sec, 600.0))),
            "log_foul_sec": float(np.log1p(min(foul_sec, 600.0))),
            "log_ti_sec": float(np.log1p(min(ti_sec, 300.0))),
        })

        # Update histories AFTER recording features
        h_p = max(r["h_passes"], 1)
        a_p = max(r["a_passes"], 1)
        h_p2 = max(r["h_passes_2m"], 1)
        a_p2 = max(r["a_passes_2m"], 1)

        log_fk_v = float(np.log1p(min(fk_sec, 600.0)))
        log_foul_v = float(np.log1p(min(foul_sec, 600.0)))
        log_ti_v = float(np.log1p(min(ti_sec, 300.0)))

        team_hist[ht].append({
            "log_fk_sec": log_fk_v, "log_foul_sec": log_foul_v, "log_ti_sec": log_ti_v,
            "fk_u05_1m": r["fk_u05_1m"], "foul_u05_1m": r["foul_u05_1m"],
            "ti_u05_1m": r["ti_u05_1m"], "corners_u15_10m": r["corners_u15_10m"],
            "ko_lb_20s": r["h_ko_lb_20s"], "wide_2m": r["h_wide_2m"],
            "wide_ratio_2m": r["h_wide_2m"] / h_p2, "lb_2m": r["h_lb_2m"],
            "duels_2m": r["h_duels_2m"], "fouls_2m": r["h_fouls_2m"], "ti_2m": r["h_ti_2m"],
            "lb_5m": r["h_longballs_5m"], "aerials_5m": r["h_aerials_5m"], "passes_5m": r["h_passes_5m"],
            "lb_ratio": r["h_longballs"] / h_p, "wide_tot_ratio": r["h_wide_tot"] / h_p,
            "fouls_for": r["h_fouls"], "fouls_ag": r["a_fouls"], "aerials": r["h_aerials"],
            "tackles": r["h_tackles"], "ti_for": r["h_ti"], "ti_ag": r["a_ti"],
            "c10m_for": r["h_corners_10m"], "c10m_ag": r["a_corners_10m"],
            "corners_for": r["h_corners"], "corners_ag": r["a_corners"],
            "f3_10m": r["h_f3_10m"], "box_10m": r["h_box_10m"], "crosses_10m": r["h_crosses_10m"],
            "blocked_10m": r["h_blocked_10m"], "clearances_10m": r["h_clearances_10m"],
            "shots_10m": r["h_shots_10m"], "f3_tot": r["h_f3_tot"], "crosses_tot": r["h_crosses"],
            "blocked_tot": r["h_blocked_tot"], "passes_tot": r["h_passes"],
        })
        team_hist[at].append({
            "log_fk_sec": log_fk_v, "log_foul_sec": log_foul_v, "log_ti_sec": log_ti_v,
            "fk_u05_1m": r["fk_u05_1m"], "foul_u05_1m": r["foul_u05_1m"],
            "ti_u05_1m": r["ti_u05_1m"], "corners_u15_10m": r["corners_u15_10m"],
            "ko_lb_20s": r["a_ko_lb_20s"], "wide_2m": r["a_wide_2m"],
            "wide_ratio_2m": r["a_wide_2m"] / a_p2, "lb_2m": r["a_lb_2m"],
            "duels_2m": r["a_duels_2m"], "fouls_2m": r["a_fouls_2m"], "ti_2m": r["a_ti_2m"],
            "lb_5m": r["a_longballs_5m"], "aerials_5m": r["a_aerials_5m"], "passes_5m": r["a_passes_5m"],
            "lb_ratio": r["a_longballs"] / a_p, "wide_tot_ratio": r["a_wide_tot"] / a_p,
            "fouls_for": r["a_fouls"], "fouls_ag": r["h_fouls"], "aerials": r["a_aerials"],
            "tackles": r["a_tackles"], "ti_for": r["a_ti"], "ti_ag": r["h_ti"],
            "c10m_for": r["a_corners_10m"], "c10m_ag": r["h_corners_10m"],
            "corners_for": r["a_corners"], "corners_ag": r["h_corners"],
            "f3_10m": r["a_f3_10m"], "box_10m": r["a_box_10m"], "crosses_10m": r["a_crosses_10m"],
            "blocked_10m": r["a_blocked_10m"], "clearances_10m": r["a_clearances_10m"],
            "shots_10m": r["a_shots_10m"], "f3_tot": r["a_f3_tot"], "crosses_tot": r["a_crosses"],
            "blocked_tot": r["a_blocked_tot"], "passes_tot": r["a_passes"],
        })
        if ref:
            ref_hist[ref].append({
                "log_fk_sec": log_fk_v, "log_foul_sec": log_foul_v,
                "tot_fouls": r["h_fouls"] + r["a_fouls"],
            })
        league_hist[lg].append({
            "fk_u05_1m": r["fk_u05_1m"], "foul_u05_1m": r["foul_u05_1m"],
            "ti_u05_1m": r["ti_u05_1m"], "corners_u15_10m": r["corners_u15_10m"],
            "log_fk_sec": log_fk_v, "log_foul_sec": log_foul_v, "log_ti_sec": log_ti_v,
            "corners_10m": r["corners_10m"],
            "tot_fouls": r["h_fouls"] + r["a_fouls"], "tot_corners": r["h_corners"] + r["a_corners"],
        })

    return pd.DataFrame(rows)


def fit_predict_survival(X_tr: np.ndarray, y_log_tr: np.ndarray, X_te: np.ndarray, cutoff_sec: float = 60.0, alpha: float = 50.0) -> np.ndarray:
    """Regress log(1+T) with Ridge and convert to P(T >= cutoff) via residual Gaussian CDF."""
    pipe = Pipeline([("sc", StandardScaler()), ("reg", Ridge(alpha=alpha))])
    pipe.fit(X_tr, y_log_tr)
    pred_tr = pipe.predict(X_tr)
    sigma = float(np.std(y_log_tr - pred_tr, ddof=1))
    sigma = max(sigma, 0.25)
    mu_te = pipe.predict(X_te)
    z = (np.log1p(cutoff_sec) - mu_te) / sigma
    return 1.0 - norm.cdf(z)


def fit_predict_poisson_u15(X_tr: np.ndarray, y_cnt_tr: np.ndarray, X_te: np.ndarray, alpha: float = 10.0) -> np.ndarray:
    """Regress expected 10m corner count lambda with PoissonRegressor -> P(X <= 1) = (1 + lam) * exp(-lam)."""
    pipe = Pipeline([("sc", StandardScaler()), ("reg", PoissonRegressor(alpha=alpha, max_iter=1000))])
    pipe.fit(X_tr, y_cnt_tr)
    lam = np.clip(pipe.predict(X_te), 0.05, 5.0)
    return (1.0 + lam) * np.exp(-lam)


def cv_select_and_eval(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    target_bin: str,
    candidate_cols: list[str],
    continuous_target: str | None = None,
    mode: str = "survival",
    odds: float | None = None,
) -> None:
    tscv = TimeSeriesSplit(n_splits=4)
    y_tr = train_df[target_bin].values
    y_te = test_df[target_bin].values

    # Rank features strictly on TRAIN (using continuous target if available for lower variance!)
    rank_y = train_df[continuous_target] if continuous_target else train_df[target_bin]
    corrs = train_df[candidate_cols].apply(lambda s: s.corr(rank_y)).dropna().sort_values(key=abs, ascending=False)
    print("Top v2 train correlations (with", continuous_target or target_bin, "):")
    for fn, cv in corrs.head(7).items():
        print(f"  {fn:22s}: {cv:+.3f}")

    # Evaluate candidate model specs via 4-fold expanding TimeSeriesSplit CV on TRAIN ONLY
    candidates = []
    for k in [3, 5, 8, len(candidate_cols)]:
        cols_k = list(corrs.head(k).index)
        X_tr_k = train_df[cols_k].values
        X_te_k = test_df[cols_k].values

        # 1. Sparse L2 LogReg
        for C in [0.02, 0.05, 0.15]:
            oof_p, oof_y = [], []
            for tr_i, va_i in tscv.split(X_tr_k):
                m = Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(C=C, max_iter=1000))])
                m.fit(X_tr_k[tr_i], y_tr[tr_i])
                oof_p.append(m.predict_proba(X_tr_k[va_i])[:, 1])
                oof_y.append(y_tr[va_i])
            oof_p = np.concatenate(oof_p)
            oof_y = np.concatenate(oof_y)
            cv_brier = brier_score_loss(oof_y, oof_p)
            cv_auc = roc_auc_score(oof_y, oof_p)
            # Fit on full train, predict test
            m = Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(C=C, max_iter=1000))])
            m.fit(X_tr_k, y_tr)
            p_te = m.predict_proba(X_te_k)[:, 1]
            candidates.append((f"LogReg(k={k},C={C})", cv_brier, cv_auc, p_te))

        # 2. Continuous Survival or Poisson
        if continuous_target and mode == "survival":
            y_cont = train_df[continuous_target].values
            for alpha in [20.0, 80.0, 250.0]:
                oof_p, oof_y = [], []
                for tr_i, va_i in tscv.split(X_tr_k):
                    p_va = fit_predict_survival(X_tr_k[tr_i], y_cont[tr_i], X_tr_k[va_i], cutoff_sec=60.0, alpha=alpha)
                    oof_p.append(p_va)
                    oof_y.append(y_tr[va_i])
                oof_p = np.concatenate(oof_p)
                oof_y = np.concatenate(oof_y)
                cv_brier = brier_score_loss(oof_y, oof_p)
                cv_auc = roc_auc_score(oof_y, oof_p)
                p_te = fit_predict_survival(X_tr_k, y_cont, X_te_k, cutoff_sec=60.0, alpha=alpha)
                candidates.append((f"Survival(k={k},a={int(alpha)})", cv_brier, cv_auc, p_te))

        if continuous_target and mode == "poisson":
            y_cont = train_df[continuous_target].values
            for alpha in [2.0, 10.0, 40.0]:
                oof_p, oof_y = [], []
                for tr_i, va_i in tscv.split(X_tr_k):
                    p_va = fit_predict_poisson_u15(X_tr_k[tr_i], y_cont[tr_i], X_tr_k[va_i], alpha=alpha)
                    oof_p.append(p_va)
                    oof_y.append(y_tr[va_i])
                oof_p = np.concatenate(oof_p)
                oof_y = np.concatenate(oof_y)
                cv_brier = brier_score_loss(oof_y, oof_p)
                cv_auc = roc_auc_score(oof_y, oof_p)
                p_te = fit_predict_poisson_u15(X_tr_k, y_cont, X_te_k, alpha=alpha)
                candidates.append((f"Poisson(k={k},a={int(alpha)})", cv_brier, cv_auc, p_te))

    # Sort strictly by TRAIN CV Brier (no peeking at test!)
    candidates.sort(key=lambda x: x[1])
    top3 = candidates[:3]
    best_name, best_cv_brier, best_cv_auc, best_p_te = top3[0]
    blend_p_te = np.mean([x[3] for x in top3], axis=0)

    print("\nTop 3 models selected STRICTLY by Train Walk-Forward CV (never peeking at test):")
    for nm, cb, ca, p_te in top3:
        te_auc = roc_auc_score(y_te, p_te)
        te_brier = brier_score_loss(y_te, p_te)
        te_ll = log_loss(y_te, np.clip(p_te, 1e-4, 1 - 1e-4))
        order = np.argsort(-p_te)
        t20 = y_te[order[: max(1, int(0.20 * len(y_te)))]].mean() * 100
        t35 = y_te[order[: max(1, int(0.35 * len(y_te)))]].mean() * 100
        print(f"  {nm:26s} | CV Brier={cb:.4f} AUC={ca:.3f} || TEST AUC={te_auc:.3f} Brier={te_brier:.4f} LL={te_ll:.4f} | Top20%={t20:5.1f}% Top35%={t35:5.1f}%")

    # Also evaluate Top-3 CV Blend
    b_auc = roc_auc_score(y_te, blend_p_te)
    b_brier = brier_score_loss(y_te, blend_p_te)
    b_ll = log_loss(y_te, np.clip(blend_p_te, 1e-4, 1 - 1e-4))
    order = np.argsort(-blend_p_te)
    t20 = y_te[order[: max(1, int(0.20 * len(y_te)))]].mean() * 100
    t35 = y_te[order[: max(1, int(0.35 * len(y_te)))]].mean() * 100
    print(f"  {'Top-3 CV Blend':26s} | {'':22s} || TEST AUC={b_auc:.3f} Brier={b_brier:.4f} LL={b_ll:.4f} | Top20%={t20:5.1f}% Top35%={t35:5.1f}%")

    if odds is not None:
        print(f"\nTest Backtest for Top-3 CV Blend @ {odds:.2f} odds (BE={100/odds:.2f}%):")
        for thr in [0.55, 0.58, 0.60, 0.62, 0.65]:
            sel = blend_p_te >= thr
            n_b = int(sel.sum())
            if n_b < 5:
                continue
            w = int(y_te[sel].sum())
            prof = w * (odds - 1.0) - (n_b - w)
            print(f"  p >= {thr:.2f}: {w:3d}/{n_b:3d} ({w/n_b*100:5.1f}%) | Profit: {prof:+6.2f}u | ROI: {prof/n_b*100:+6.1f}%")
    else:
        print("\nTest Thresholds for Top-3 CV Blend:")
        for thr in [0.78, 0.80, 0.83, 0.85, 0.88]:
            sel = blend_p_te >= thr
            n_b = int(sel.sum())
            if n_b < 5:
                continue
            w = int(y_te[sel].sum())
            wr = w / n_b
            print(f"  p >= {thr:.2f}: {w:3d}/{n_b:3d} ({wr*100:5.1f}%) | Fair odds: {1/wr:.2f}")


def main() -> None:
    raw = pd.read_csv(DATA_PATH)
    fdf = build_v2_features(raw)
    train_df = fdf[(fdf["date_dt"] < pd.Timestamp(SPLIT_DATE, tz="UTC")) & (fdf["min_games"] >= 1)].copy()
    test_df = fdf[fdf["date_dt"] >= pd.Timestamp(SPLIT_DATE, tz="UTC")].copy()

    print(f"v2 Evaluation on EXACT same split: Train={len(train_df)} | Test={len(test_df)}")

    print("\n" + "=" * 90)
    print("1. FREE KICK TAKEN U0.5 (1m)  [v1 best: AUC=0.577, Brier=0.1495, Top35%=88.5%]")
    print("=" * 90)
    fk_cols = [
        "is_pl", "is_laliga", "is_ligue1", "is_bundesliga", "is_seriea",
        "lg_log_fk", "sum_log_fk", "sum_log_foul", "sum_fk_u05", "sum_foul_u05",
        "sum_ko_lb_20s", "sum_duels_2m", "sum_fouls_2m", "sum_lb_2m",
        "sum_aerials_5m", "sum_lb_ratio", "sum_fouls_for", "sum_fouls_ag",
        "sum_aerials", "sum_tackles", "ref_log_fk", "ref_fouls",
    ]
    cv_select_and_eval(train_df, test_df, "fk_u05_1m", fk_cols, continuous_target="log_fk_sec", mode="survival")

    print("\n" + "=" * 90)
    print("2. THROW-IN TAKEN U0.5 (1m) [@1.72]  [v1 best: AUC=0.605, Brier=0.2404, 26/37=70.3% (+20.9% ROI)]")
    print("=" * 90)
    ti_cols = [
        "is_pl", "is_laliga", "is_ligue1", "is_bundesliga", "is_seriea",
        "lg_log_ti", "sum_log_ti", "sum_ti_u05", "sum_ko_lb_20s", "sum_wide_2m",
        "sum_wide_ratio_2m", "sum_lb_2m", "sum_duels_2m", "sum_ti_2m",
        "sum_lb_5m", "sum_aerials_5m", "sum_passes_5m", "sum_lb_ratio",
        "sum_wide_tot_ratio", "sum_ti_tot",
    ]
    cv_select_and_eval(train_df, test_df, "ti_u05_1m", ti_cols, continuous_target="log_ti_sec", mode="survival", odds=1.72)

    print("\n" + "=" * 90)
    print("3. CORNERS TAKEN U1.5 (10m)  [v1 best: AUC=0.532, Brier=0.1985 (const=0.1976), Top20%=74.3%]")
    print("=" * 90)
    c_cols = [
        "is_pl", "is_laliga", "is_ligue1", "is_bundesliga", "is_seriea",
        "lg_c10m", "sum_c_u15", "exp_c10m_matchup", "exp_corners_matchup",
        "sum_f3_10m", "sum_box_10m", "sum_crosses_10m", "sum_blocked_10m",
        "sum_clearances_10m", "sum_shots_10m", "sum_f3_tot", "sum_crosses_tot",
        "sum_blocked_tot", "diff_passes", "h_att_vs_a_def",
    ]
    cv_select_and_eval(train_df, test_df, "corners_u15_10m", c_cols, continuous_target="corners_10m", mode="poisson")


if __name__ == "__main__":
    main()
