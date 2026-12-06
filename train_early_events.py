"""Train, backtest, and analyze predictive patterns for:
  1. Under 0.5 Free Kick in 1 min (fk_u05_1m & foul_u05_1m)
  2. Under 0.5 Throw-In in 1 min (ti_u05_1m)  -- benchmarked at 1.72 odds (58.14% BE)
  3. Under 1.5 Corners in 10 min (corners_u15_10m)

Strictly leak-free chronological rolling features (only prior matches used),
trained on Aug-Oct 2026 and tested on unseen Nov-Dec 2026 matches.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

DATA_PATH = Path("whoscored_rich_dataset.csv")
SPLIT_DATE = "2026-11-01"


def build_rolling_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values("date_utc").reset_index(drop=True).copy()
    df["date_dt"] = pd.to_datetime(df["date_utc"], utc=True)

    # Track prior team histories (list of dicts)
    team_hist: dict[str, list[dict]] = defaultdict(list)
    ref_hist: dict[str, list[dict]] = defaultdict(list)
    league_hist: dict[str, list[dict]] = defaultdict(list)

    def shrunk_mean(vals: list[float], prior: float, k: float = 5.0) -> float:
        n = len(vals)
        if n == 0:
            return prior
        return (sum(vals) + k * prior) / (n + k)

    def last_n_mean(vals: list[float], n: int, prior: float, k: float = 3.0) -> float:
        sub = vals[-n:]
        return shrunk_mean(sub, prior, k=k)

    feat_rows = []

    for _, r in df.iterrows():
        lg = r["league"]
        ht = r["home_team"]
        at = r["away_team"]
        ref = r["referee"] if pd.notna(r["referee"]) else ""

        lh = league_hist[lg]
        # League priors (expanding, strictly prior)
        lg_fk_u05 = shrunk_mean([x["fk_u05_1m"] for x in lh], 0.83, k=10)
        lg_foul_u05 = shrunk_mean([x["foul_u05_1m"] for x in lh], 0.78, k=10)
        lg_ti_u05 = shrunk_mean([x["ti_u05_1m"] for x in lh], 0.51, k=10)
        lg_c_u15 = shrunk_mean([x["corners_u15_10m"] for x in lh], 0.78, k=10)
        lg_fouls = shrunk_mean([x["tot_fouls"] for x in lh], 23.0, k=10)
        lg_ti = shrunk_mean([x["tot_ti"] for x in lh], 38.0, k=10)
        lg_corners = shrunk_mean([x["tot_corners"] for x in lh], 9.8, k=10)
        lg_passes = shrunk_mean([x["tot_passes"] for x in lh], 900.0, k=10)
        lg_lb_ratio = shrunk_mean([x["lb_ratio"] for x in lh], 0.11, k=10)

        def team_stats(team: str) -> dict:
            th = team_hist[team]
            n = len(th)
            return {
                "n": n,
                "fk_u05": shrunk_mean([x["fk_u05_1m"] for x in th], lg_fk_u05, k=6),
                "foul_u05": shrunk_mean([x["foul_u05_1m"] for x in th], lg_foul_u05, k=6),
                "ti_u05": shrunk_mean([x["ti_u05_1m"] for x in th], lg_ti_u05, k=6),
                "ti_u05_l5": last_n_mean([x["ti_u05_1m"] for x in th], 5, lg_ti_u05, k=3),
                "c_u15": shrunk_mean([x["corners_u15_10m"] for x in th], lg_c_u15, k=6),
                "fouls_for": shrunk_mean([x["fouls_for"] for x in th], lg_fouls / 2, k=4),
                "fouls_ag": shrunk_mean([x["fouls_ag"] for x in th], lg_fouls / 2, k=4),
                "fouls_5m": shrunk_mean([x["fouls_5m"] for x in th], 1.2, k=4),
                "ti_for": shrunk_mean([x["ti_for"] for x in th], lg_ti / 2, k=4),
                "ti_ag": shrunk_mean([x["ti_ag"] for x in th], lg_ti / 2, k=4),
                "ti_5m": shrunk_mean([x["ti_5m"] for x in th], 2.0, k=4),
                "ti_10m": shrunk_mean([x["ti_10m"] for x in th], 4.0, k=4),
                "corners_for": shrunk_mean([x["corners_for"] for x in th], lg_corners / 2, k=4),
                "corners_ag": shrunk_mean([x["corners_ag"] for x in th], lg_corners / 2, k=4),
                "corners_10m_for": shrunk_mean([x["corners_10m_for"] for x in th], 0.45, k=5),
                "corners_10m_ag": shrunk_mean([x["corners_10m_ag"] for x in th], 0.45, k=5),
                "shots_for": shrunk_mean([x["shots_for"] for x in th], 12.0, k=4),
                "shots_ag": shrunk_mean([x["shots_ag"] for x in th], 12.0, k=4),
                "shots_10m_for": shrunk_mean([x["shots_10m_for"] for x in th], 1.1, k=4),
                "passes": shrunk_mean([x["passes"] for x in th], lg_passes / 2, k=4),
                "passes_5m": shrunk_mean([x["passes_5m"] for x in th], 24.0, k=4),
                "lb_ratio": shrunk_mean([x["lb_ratio"] for x in th], lg_lb_ratio, k=4),
                "lb_5m": shrunk_mean([x["lb_5m"] for x in th], 3.0, k=4),
                "crosses": shrunk_mean([x["crosses"] for x in th], 16.0, k=4),
                "tackles": shrunk_mean([x["tackles"] for x in th], 16.0, k=4),
                "tackles_5m": shrunk_mean([x["tackles_5m"] for x in th], 1.0, k=4),
                "aerials": shrunk_mean([x["aerials"] for x in th], 26.0, k=4),
                "aerials_5m": shrunk_mean([x["aerials_5m"] for x in th], 1.6, k=4),
                "clearances": shrunk_mean([x["clearances"] for x in th], 20.0, k=4),
            }

        hs = team_stats(ht)
        as_ = team_stats(at)

        rh = ref_hist[ref]
        ref_n = len(rh)
        ref_fouls = shrunk_mean([x["tot_fouls"] for x in rh], lg_fouls, k=6)
        ref_fk_u05 = shrunk_mean([x["fk_u05_1m"] for x in rh], lg_fk_u05, k=6)
        ref_foul_u05 = shrunk_mean([x["foul_u05_1m"] for x in rh], lg_foul_u05, k=6)

        feat_rows.append({
            "game_id": r["game_id"],
            "date_dt": r["date_dt"],
            "league": lg,
            "home_team": ht,
            "away_team": at,
            "min_games": min(hs["n"], as_["n"]),
            # League dummies & priors
            "is_pl": int(lg == "ENG-Premier League"),
            "is_laliga": int(lg == "ESP-La Liga"),
            "is_ligue1": int(lg == "FRA-Ligue 1"),
            "is_bundesliga": int(lg == "GER-Bundesliga"),
            "is_seriea": int(lg == "ITA-Serie A"),
            "lg_fk_u05": lg_fk_u05,
            "lg_foul_u05": lg_foul_u05,
            "lg_ti_u05": lg_ti_u05,
            "lg_c_u15": lg_c_u15,
            # Combined team style features
            "sum_fk_u05": hs["fk_u05"] + as_["fk_u05"],
            "sum_foul_u05": hs["foul_u05"] + as_["foul_u05"],
            "sum_ti_u05": hs["ti_u05"] + as_["ti_u05"],
            "sum_ti_u05_l5": hs["ti_u05_l5"] + as_["ti_u05_l5"],
            "sum_c_u15": hs["c_u15"] + as_["c_u15"],
            "sum_fouls_for": hs["fouls_for"] + as_["fouls_for"],
            "sum_fouls_ag": hs["fouls_ag"] + as_["fouls_ag"],
            "sum_fouls_5m": hs["fouls_5m"] + as_["fouls_5m"],
            "sum_ti_for": hs["ti_for"] + as_["ti_for"],
            "sum_ti_ag": hs["ti_ag"] + as_["ti_ag"],
            "sum_ti_total": hs["ti_for"] + hs["ti_ag"] + as_["ti_for"] + as_["ti_ag"],
            "sum_ti_5m": hs["ti_5m"] + as_["ti_5m"],
            "sum_ti_10m": hs["ti_10m"] + as_["ti_10m"],
            "sum_corners_for": hs["corners_for"] + as_["corners_for"],
            "sum_corners_ag": hs["corners_ag"] + as_["corners_ag"],
            "sum_corners_total": hs["corners_for"] + hs["corners_ag"] + as_["corners_for"] + as_["corners_ag"],
            "sum_corners_10m": hs["corners_10m_for"] + hs["corners_10m_ag"] + as_["corners_10m_for"] + as_["corners_10m_ag"],
            "sum_shots_for": hs["shots_for"] + as_["shots_for"],
            "sum_shots_10m": hs["shots_10m_for"] + as_["shots_10m_for"],
            "sum_passes": hs["passes"] + as_["passes"],
            "diff_passes": abs(hs["passes"] - as_["passes"]),
            "sum_passes_5m": hs["passes_5m"] + as_["passes_5m"],
            "sum_lb_ratio": hs["lb_ratio"] + as_["lb_ratio"],
            "sum_lb_5m": hs["lb_5m"] + as_["lb_5m"],
            "sum_crosses": hs["crosses"] + as_["crosses"],
            "sum_tackles": hs["tackles"] + as_["tackles"],
            "sum_tackles_5m": hs["tackles_5m"] + as_["tackles_5m"],
            "sum_aerials": hs["aerials"] + as_["aerials"],
            "sum_aerials_5m": hs["aerials_5m"] + as_["aerials_5m"],
            "sum_clearances": hs["clearances"] + as_["clearances"],
            # Ref features
            "ref_fouls": ref_fouls,
            "ref_fk_u05": ref_fk_u05,
            "ref_foul_u05": ref_foul_u05,
            # Targets
            "fk_u05_1m": int(r["fk_u05_1m"]),
            "foul_u05_1m": int(r["foul_u05_1m"]),
            "ti_u05_1m": int(r["ti_u05_1m"]),
            "corners_u15_10m": int(r["corners_u15_10m"]),
        })

        # Update histories AFTER recording features (strictly zero leakage!)
        if r.get("_is_upcoming", 0) == 1:
            continue
        h_passes = max(r["h_passes"], 1)
        a_passes = max(r["a_passes"], 1)
        tot_passes = h_passes + a_passes
        tot_lb = r["h_longballs"] + r["a_longballs"]

        team_hist[ht].append({
            "fk_u05_1m": r["fk_u05_1m"],
            "foul_u05_1m": r["foul_u05_1m"],
            "ti_u05_1m": r["ti_u05_1m"],
            "corners_u15_10m": r["corners_u15_10m"],
            "fouls_for": r["h_fouls"],
            "fouls_ag": r["a_fouls"],
            "fouls_5m": r["h_fouls_5m"] + r["a_fouls_5m"],
            "ti_for": r["h_ti"],
            "ti_ag": r["a_ti"],
            "ti_5m": r["h_ti_5m"] + r["a_ti_5m"],
            "ti_10m": r["h_ti_10m"] + r["a_ti_10m"],
            "corners_for": r["h_corners"],
            "corners_ag": r["a_corners"],
            "corners_10m_for": r["h_corners_10m"],
            "corners_10m_ag": r["a_corners_10m"],
            "shots_for": r["h_shots"],
            "shots_ag": r["a_shots"],
            "shots_10m_for": r["h_shots_10m"],
            "passes": r["h_passes"],
            "passes_5m": r["h_passes_5m"],
            "lb_ratio": r["h_longballs"] / h_passes,
            "lb_5m": r["h_longballs_5m"],
            "crosses": r["h_crosses"],
            "tackles": r["h_tackles"],
            "tackles_5m": r["h_tackles_5m"],
            "aerials": r["h_aerials"],
            "aerials_5m": r["h_aerials_5m"],
            "clearances": r["h_clearances"],
        })
        team_hist[at].append({
            "fk_u05_1m": r["fk_u05_1m"],
            "foul_u05_1m": r["foul_u05_1m"],
            "ti_u05_1m": r["ti_u05_1m"],
            "corners_u15_10m": r["corners_u15_10m"],
            "fouls_for": r["a_fouls"],
            "fouls_ag": r["h_fouls"],
            "fouls_5m": r["h_fouls_5m"] + r["a_fouls_5m"],
            "ti_for": r["a_ti"],
            "ti_ag": r["h_ti"],
            "ti_5m": r["h_ti_5m"] + r["a_ti_5m"],
            "ti_10m": r["h_ti_10m"] + r["a_ti_10m"],
            "corners_for": r["a_corners"],
            "corners_ag": r["h_corners"],
            "corners_10m_for": r["a_corners_10m"],
            "corners_10m_ag": r["h_corners_10m"],
            "shots_for": r["a_shots"],
            "shots_ag": r["h_shots"],
            "shots_10m_for": r["a_shots_10m"],
            "passes": r["a_passes"],
            "passes_5m": r["a_passes_5m"],
            "lb_ratio": r["a_longballs"] / a_passes,
            "lb_5m": r["a_longballs_5m"],
            "crosses": r["a_crosses"],
            "tackles": r["a_tackles"],
            "tackles_5m": r["a_tackles_5m"],
            "aerials": r["a_aerials"],
            "aerials_5m": r["a_aerials_5m"],
            "clearances": r["a_clearances"],
        })
        if ref:
            ref_hist[ref].append({
                "tot_fouls": r["h_fouls"] + r["a_fouls"],
                "fk_u05_1m": r["fk_u05_1m"],
                "foul_u05_1m": r["foul_u05_1m"],
            })
        league_hist[lg].append({
            "fk_u05_1m": r["fk_u05_1m"],
            "foul_u05_1m": r["foul_u05_1m"],
            "ti_u05_1m": r["ti_u05_1m"],
            "corners_u15_10m": r["corners_u15_10m"],
            "tot_fouls": r["h_fouls"] + r["a_fouls"],
            "tot_ti": r["h_ti"] + r["a_ti"],
            "tot_corners": r["h_corners"] + r["a_corners"],
            "tot_passes": tot_passes,
            "lb_ratio": tot_lb / tot_passes,
        })

    return pd.DataFrame(feat_rows)


MARKETS = [
    (
        "1. Free Kick Taken U0.5 (1m)",
        "fk_u05_1m",
        [
            "is_pl", "is_laliga", "is_ligue1", "is_bundesliga", "is_seriea",
            "lg_fk_u05", "sum_fk_u05", "sum_foul_u05", "sum_fouls_for", "sum_fouls_ag",
            "sum_fouls_5m", "sum_tackles", "sum_tackles_5m", "sum_aerials", "sum_aerials_5m",
            "sum_lb_ratio", "sum_passes", "ref_fouls", "ref_fk_u05",
        ],
        None,
    ),
    (
        "1b. First Foul Blown U0.5 (1m)",
        "foul_u05_1m",
        [
            "is_pl", "is_laliga", "is_ligue1", "is_bundesliga", "is_seriea",
            "lg_foul_u05", "sum_foul_u05", "sum_fk_u05", "sum_fouls_for", "sum_fouls_ag",
            "sum_fouls_5m", "sum_tackles", "sum_tackles_5m", "sum_aerials", "sum_aerials_5m",
            "sum_lb_ratio", "sum_passes", "ref_fouls", "ref_foul_u05",
        ],
        None,
    ),
    (
        "2. Throw-In Taken U0.5 (1m) [@1.72]",
        "ti_u05_1m",
        [
            "is_pl", "is_laliga", "is_ligue1", "is_bundesliga", "is_seriea",
            "lg_ti_u05", "sum_ti_u05", "sum_ti_u05_l5", "sum_ti_total", "sum_ti_5m",
            "sum_ti_10m", "sum_lb_ratio", "sum_lb_5m", "sum_passes", "sum_passes_5m",
            "sum_aerials", "sum_aerials_5m", "sum_clearances",
        ],
        1.72,
    ),
    (
        "3. Corners Taken U1.5 (10m)",
        "corners_u15_10m",
        [
            "is_pl", "is_laliga", "is_ligue1", "is_bundesliga", "is_seriea",
            "lg_c_u15", "sum_c_u15", "sum_corners_total", "sum_corners_10m",
            "sum_shots_for", "sum_shots_10m", "sum_crosses", "sum_passes",
            "diff_passes", "sum_clearances", "sum_lb_ratio",
        ],
        None,
    ),
]


def eval_probs(y_true: np.ndarray, p: np.ndarray) -> tuple[float, float, float]:
    p_clip = np.clip(p, 1e-4, 1 - 1e-4)
    auc = roc_auc_score(y_true, p_clip)
    brier = brier_score_loss(y_true, p_clip)
    ll = log_loss(y_true, p_clip)
    return auc, brier, ll


def main() -> None:
    raw = pd.read_csv(DATA_PATH)
    fdf = build_rolling_features(raw)

    train_mask = fdf["date_dt"] < pd.Timestamp(SPLIT_DATE, tz="UTC")
    test_mask = fdf["date_dt"] >= pd.Timestamp(SPLIT_DATE, tz="UTC")
    # Drop earliest matches with 0 history from training? Keep >= 1 game so rolling stats are informative
    train_df = fdf[train_mask & (fdf["min_games"] >= 1)].copy()
    test_df = fdf[test_mask].copy()

    print(f"Chronological split at {SPLIT_DATE}:")
    print(f"  Train: {len(train_df)} matches ({train_df['date_dt'].min().date()} to {train_df['date_dt'].max().date()})")
    print(f"  Test : {len(test_df)} matches ({test_df['date_dt'].min().date()} to {test_df['date_dt'].max().date()})")

    for title, target, cols, odds in MARKETS:
        print("\n" + "=" * 78)
        print(f"MARKET: {title}")
        print("=" * 78)

        X_tr, y_tr = train_df[cols].values, train_df[target].values
        X_te, y_te = test_df[cols].values, test_df[target].values

        print(f"Train base rate: {y_tr.mean()*100:.2f}% (n={len(y_tr)}) | Test base rate: {y_te.mean()*100:.2f}% (n={len(y_te)})")

        # Top univariate correlations on TRAIN only (no leakage)
        corrs = train_df[cols].apply(lambda s: s.corr(train_df[target])).dropna().sort_values(key=abs, ascending=False)
        print("Top train correlations with target:")
        for fname, cval in corrs.head(6).items():
            print(f"  {fname:20s}: {cval:+.3f}")

        # Baselines & Models
        p_const = np.full(len(y_te), y_tr.mean())
        lg_rates = train_df.groupby("league")[target].mean().to_dict()
        p_lg = test_df["league"].map(lg_rates).fillna(y_tr.mean()).values

        lr_strong = Pipeline([
            ("sc", StandardScaler()),
            ("clf", LogisticRegression(C=0.05, max_iter=1000)),
        ])
        lr_med = Pipeline([
            ("sc", StandardScaler()),
            ("clf", LogisticRegression(C=0.25, max_iter=1000)),
        ])
        rf = RandomForestClassifier(
            n_estimators=400, max_depth=3, min_samples_leaf=15, random_state=42
        )
        hgb = HistGradientBoostingClassifier(
            max_depth=2, max_iter=80, learning_rate=0.04, min_samples_leaf=20, l2_regularization=5.0, random_state=42
        )

        lr_strong.fit(X_tr, y_tr)
        lr_med.fit(X_tr, y_tr)
        rf.fit(X_tr, y_tr)
        hgb.fit(X_tr, y_tr)

        p_lr_s = lr_strong.predict_proba(X_te)[:, 1]
        p_lr_m = lr_med.predict_proba(X_te)[:, 1]
        p_rf = rf.predict_proba(X_te)[:, 1]
        p_hgb = hgb.predict_proba(X_te)[:, 1]
        p_ens = 0.5 * p_lr_s + 0.5 * p_rf

        models = [
            ("Const Baseline", p_const),
            ("League Prior", p_lg),
            ("LogReg (C=0.05)", p_lr_s),
            ("LogReg (C=0.25)", p_lr_m),
            ("RandomForest (d=3)", p_rf),
            ("HistGB (d=2)", p_hgb),
            ("Ensemble (LR+RF)", p_ens),
        ]

        print("\nOut-of-sample TEST metrics (Nov-Dec 2026):")
        print(f"  {'Model':20s} | {'AUC':>6s} | {'Brier':>6s} | {'LogLoss':>7s} | {'Top20% Hit':>10s} | {'Top35% Hit':>10s} | {'Bot25% Hit':>10s}")
        best_name, best_p, best_brier = None, None, 999.0
        for name, p in models:
            auc, brier, ll = eval_probs(y_te, p)
            order = np.argsort(-p)
            top20 = y_te[order[: max(1, int(0.20 * len(y_te)))]].mean() * 100
            top35 = y_te[order[: max(1, int(0.35 * len(y_te)))]].mean() * 100
            bot25 = y_te[order[-max(1, int(0.25 * len(y_te))):]].mean() * 100
            print(f"  {name:20s} | {auc:6.3f} | {brier:6.4f} | {ll:7.4f} | {top20:9.1f}% | {top35:9.1f}% | {bot25:9.1f}%")
            if name not in ("Const Baseline",) and brier < best_brier:
                best_brier = brier
                best_name = name
                best_p = p

        # Print threshold betting / hit-rate table for the best model
        print(f"\nBest calibrated model on test: {best_name} (Brier={best_brier:.4f})")
        if odds is not None:
            be = 1.0 / odds
            print(f"Backtest at {odds:.2f} odds (break-even = {be*100:.2f}%):")
            for thr in [0.55, 0.58, 0.60, 0.62, 0.65, 0.68]:
                sel = best_p >= thr
                n_bets = int(sel.sum())
                if n_bets == 0:
                    continue
                wins = int(y_te[sel].sum())
                wr = wins / n_bets
                profit = wins * (odds - 1.0) - (n_bets - wins)
                roi = profit / n_bets * 100
                print(f"  p >= {thr:.2f}: {wins:3d}/{n_bets:3d} ({wr*100:5.1f}%) | Profit: {profit:+6.2f}u | ROI: {roi:+6.1f}%")

            # Also check pure Serie A rule on test
            sa_sel = (test_df["is_seriea"] == 1).values
            sa_n = int(sa_sel.sum())
            sa_w = int(y_te[sa_sel].sum())
            sa_prof = sa_w * (odds - 1.0) - (sa_n - sa_w)
            print(f"  Pure Serie A test: {sa_w:3d}/{sa_n:3d} ({sa_w/sa_n*100:5.1f}%) | Profit: {sa_prof:+6.2f}u | ROI: {sa_prof/sa_n*100:+6.1f}%")
        else:
            for thr in [0.75, 0.80, 0.83, 0.85, 0.88]:
                sel = best_p >= thr
                n_bets = int(sel.sum())
                if n_bets < 5:
                    continue
                wins = int(y_te[sel].sum())
                wr = wins / n_bets
                fair_odds = 1.0 / wr if wr > 0 else 99.0
                print(f"  p >= {thr:.2f}: {wins:3d}/{n_bets:3d} ({wr*100:5.1f}%) | Fair odds: {fair_odds:.2f}")


if __name__ == "__main__":
    main()
