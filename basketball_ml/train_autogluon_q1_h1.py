"""
AutoGluon Tabular AutoML Pipeline for Exact GokaBet Bookmaker Lines:
  - 1st Quarter Both Teams At Least X Points: 18+, 22+, 25+
  - 1st Half    Both Teams At Least Y Points: 30+, 35+, 40+, 50+

1) Builds strictly chronological zero-lookahead features from scoreprob_bb_quarters.csv
   (including bookmaker total_line, expected scores, league & team rolling Q1/H1 pace/volatility,
   and analytical normal-CDF priors).
2) Trains AutoGluon TabularPredictor (LightGBM, CatBoost, XGBoost, RF, ExtraTrees, WeightedEnsemble)
   with 5-fold bagging & log_loss optimization on an 80/20 chronological split for strict OOS metrics,
   then trains production models on 100% of historical games.
3) Matches live GokaBet lines (gokabet_bb_lines.csv) to ScoreProb upcoming & historical team stats,
   scores BOTH Yes and No sides, computes de-vigged Edge & EV%, and saves ranked picks to:
   basketball_ml/gokabet_q1_h1_ev_picks.csv
"""

import csv
import math
import os
import re
import shutil
import warnings
from difflib import SequenceMatcher

import numpy as np
import pandas as pd
from autogluon.tabular import TabularPredictor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

from train_q1_h1_both_teams import (
    HIST_CSV,
    UPCOMING_CSV,
    ZeroLookaheadFeatureBuilder,
    add_threshold_priors,
    ffloat,
    load_csv,
)

warnings.filterwarnings("ignore")

DIR = os.path.dirname(os.path.abspath(__file__))
GOKA_CSV = os.path.join(DIR, "gokabet_bb_lines.csv")
MODELS_DIR = os.path.join(DIR, "autogluon_q1_h1_models")
OUT_EV_CSV = os.path.join(DIR, "gokabet_q1_h1_ev_picks.csv")

# Exact GokaBet bookmaker lines
Q1_BOOK_LINES = [18, 22, 25]
H1_BOOK_LINES = [30, 35, 40, 50]

BASE_COLS = [
    "has_exp", "exp_h", "exp_a", "exp_min", "exp_max", "exp_tot", "exp_diff",
    "home_prob", "min_wp", "tl", "o_prob",
    "lq1", "lq1_std", "lq1_sh", "log_nq",
    "lh1", "lh1_std", "lh1_sh", "log_nh",
    "hq1_f", "hq1_a", "aq1_f", "aq1_a",
    "hh1_f", "hh1_a", "ah1_f", "ah1_a",
    "sp_q1_h", "sp_q1_a", "sp_q1_min",
    "tm_q1_h", "tm_q1_a", "tm_q1_min",
    "mu_q1_h", "mu_q1_a", "mu_q1_min",
    "sp_h1_h", "sp_h1_a", "sp_h1_min",
    "tm_h1_h", "tm_h1_a", "tm_h1_min",
    "mu_h1_h", "mu_h1_a", "mu_h1_min",
    "h_gp", "a_gp", "h_rest", "a_rest",
    "is_12m", "min_gp",
]
PRIOR_COLS = ["z_h", "z_a", "z_min", "p_norm_both"]
ALL_COLS = BASE_COLS + PRIOR_COLS

OUT_PICKS_Q1 = os.path.join(DIR, "picks_q1_both_teams.csv")
OUT_PICKS_H1 = os.path.join(DIR, "picks_h1_both_teams.csv")


def _to_logit(p: np.ndarray) -> np.ndarray:
    p_c = np.clip(np.asarray(p, dtype=np.float64), 1e-5, 1.0 - 1e-5)
    return np.log(p_c / (1.0 - p_c)).reshape(-1, 1)


def fit_platt(p_oof: np.ndarray, y: np.ndarray) -> LogisticRegression:
    """Fit 1D Platt (logit) calibration on out-of-fold probabilities."""
    cal = LogisticRegression(C=10.0, max_iter=500)
    cal.fit(_to_logit(p_oof), y)
    return cal


def apply_platt(cal: LogisticRegression | None, p: np.ndarray) -> np.ndarray:
    if cal is None:
        return np.asarray(p, dtype=np.float64)
    return cal.predict_proba(_to_logit(p))[:, 1]


def norm_name(s: str) -> str:
    s = (s or "").lower()
    s = re.sub(r"\b(bc|bk|kk|cb|cd|club|basket|basketball|baloncesto|pallacanestro|as|sk|fc|sc|w|women)\b", " ", s)
    s = re.sub(r"[^a-z0-9]+", " ", s).strip()
    return s


def sim(a: str, b: str) -> float:
    na, nb = norm_name(a), norm_name(b)
    if not na or not nb:
        return 0.0
    if na == nb or na in nb or nb in na:
        return 0.95
    return SequenceMatcher(None, na, nb).ratio()


def build_training_arrays(hist):
    hist.sort(key=lambda r: (int(ffloat(r.get("ts"), 0)), r.get("date", ""), r.get("game_id", "")))
    fb = ZeroLookaheadFeatureBuilder()

    q1_X, q1_meta, q1_min = [], [], []
    h1_X, h1_meta, h1_min = [], [], []

    # Also track team_name -> team_id and league_name -> league_id for GokaBet fallback matching
    team_name_to_id = {}
    league_name_to_id = {}

    for row in hist:
        if row.get("home") and row.get("home_id"):
            team_name_to_id[row["home"]] = row["home_id"]
        if row.get("away") and row.get("away_id"):
            team_name_to_id[row["away"]] = row["away_id"]
        if row.get("league") and row.get("league_id"):
            league_name_to_id[f"{row.get('country', '')} {row['league']}"] = row["league_id"]

        feats, meta = fb.extract(row)
        has_4q = int(ffloat(row.get("has_4q"), 0))
        if has_4q == 1:
            hq1 = ffloat(row.get("home_q1"))
            aq1 = ffloat(row.get("away_q1"))
            if hq1 is not None and aq1 is not None and (hq1 + aq1) > 0:
                q1_X.append(feats)
                q1_meta.append(meta)
                q1_min.append(min(hq1, aq1))

        hh1 = ffloat(row.get("home_h1"))
        ah1 = ffloat(row.get("away_h1"))
        if hh1 is not None and ah1 is not None and hh1 > 0 and ah1 > 0:
            h1_X.append(feats)
            h1_meta.append(meta)
            h1_min.append(min(hh1, ah1))

        fb.update(row)

    return (
        fb,
        np.array(q1_X, dtype=np.float64), q1_meta, np.array(q1_min, dtype=np.float64),
        np.array(h1_X, dtype=np.float64), h1_meta, np.array(h1_min, dtype=np.float64),
        team_name_to_id, league_name_to_id,
    )


def fit_ag_line(tag, market_key, thresh, X_base, metas, y_min_scores, time_limit=30):
    y = (y_min_scores >= thresh).astype(int)
    n = len(y)
    split = int(n * 0.80)
    if y[:split].sum() < 20 or (split - y[:split].sum()) < 20 or y[split:].sum() < 5:
        print(f"  [SKIP] {tag}: insufficient positives (train={y[:split].sum()}, test={y[split:].sum()})")
        return None

    X_full = add_threshold_priors(X_base, metas, market_key, thresh)
    df_full = pd.DataFrame(X_full, columns=ALL_COLS)
    df_full["target"] = y

    tr_df = df_full.iloc[:split].copy()
    te_df = df_full.iloc[split:].copy()
    y_te = te_df["target"].values

    eval_dir = os.path.join(MODELS_DIR, f"_eval_{tag}")
    if os.path.exists(eval_dir):
        shutil.rmtree(eval_dir)

    pred_eval = TabularPredictor(
        label="target",
        problem_type="binary",
        eval_metric="log_loss",
        path=eval_dir,
        verbosity=0,
    )
    pred_eval.fit(
        train_data=tr_df,
        presets="medium_quality",
        time_limit=time_limit,
        num_bag_folds=5,
        num_stack_levels=0,
        excluded_model_types=["KNN", "NN_TORCH", "FASTAI"],
    )
    p_oos_raw = pred_eval.predict_proba(te_df.drop(columns=["target"]))[1].values
    # Fit Platt calibration strictly on training OOF probabilities (zero leakage)
    p_tr_oof = pred_eval.predict_proba_oof()[1].values
    cal_eval = fit_platt(p_tr_oof, tr_df["target"].values)
    p_oos = apply_platt(cal_eval, p_oos_raw)

    auc = roc_auc_score(y_te, p_oos)
    ll_raw = log_loss(y_te, np.clip(p_oos_raw, 1e-6, 1 - 1e-6))
    ll = log_loss(y_te, np.clip(p_oos, 1e-6, 1 - 1e-6))
    brier = brier_score_loss(y_te, p_oos)
    best_m = pred_eval.model_best

    # Hit rate on high-confidence Yes (>=75%) and No (<=25%)
    m_yes = p_oos >= 0.75
    m_no = p_oos <= 0.25
    yes_str = f"{y_te[m_yes].mean()*100:5.1f}% ({int(m_yes.sum()):3d})" if m_yes.sum() >= 5 else f"  --  ({int(m_yes.sum()):3d})"
    no_str = f"{(1 - y_te[m_no]).mean()*100:5.1f}% ({int(m_no.sum()):3d})" if m_no.sum() >= 5 else f"  --  ({int(m_no.sum()):3d})"

    print(
        f"  {tag:8s} | Base={y_te.mean()*100:5.1f}% | AUC={auc:.4f} | LL={ll:.4f} (raw {ll_raw:.4f}) | Brier={brier:.4f} "
        f"| Yes>=75%: {yes_str} | No>=75%: {no_str} | Best={best_m}",
        flush=True,
    )
    shutil.rmtree(eval_dir, ignore_errors=True)

    # Fit production AutoGluon model on 100% of historical games + Platt calibrator on 5-fold OOF
    prod_dir = os.path.join(MODELS_DIR, tag)
    if os.path.exists(prod_dir):
        shutil.rmtree(prod_dir)

    pred_prod = TabularPredictor(
        label="target",
        problem_type="binary",
        eval_metric="log_loss",
        path=prod_dir,
        verbosity=0,
    )
    pred_prod.fit(
        train_data=df_full,
        presets="medium_quality",
        time_limit=time_limit,
        num_bag_folds=5,
        num_stack_levels=0,
        excluded_model_types=["KNN", "NN_TORCH", "FASTAI"],
    )
    p_prod_oof = pred_prod.predict_proba_oof()[1].values
    cal_prod = fit_platt(p_prod_oof, df_full["target"].values)
    # Save calibrator coefficients for --predict-only reuse
    import json as _json
    with open(os.path.join(prod_dir, "platt_cal.json"), "w", encoding="utf-8") as _f:
        _json.dump({"coef": float(cal_prod.coef_[0][0]), "intercept": float(cal_prod.intercept_[0])}, _f)
    return (pred_prod, cal_prod)


def match_goka_to_scoreprob(goka_game, sp_upcoming, team_name_to_id, league_name_to_id):
    """Match a GokaBet game to ScoreProb upcoming row (or construct from GokaBet bookmaker lines)."""
    gh, ga = goka_game["home"], goka_game["away"]
    gts = int(ffloat(goka_game.get("ts"), 0))

    best_row = None
    best_score = 0.0
    best_swapped = False
    for sp in sp_upcoming:
        sts = int(ffloat(sp.get("ts"), 0))
        if gts > 0 and sts > 0 and abs(gts - sts) > 24 * 3600:
            continue
        sh, sa = sp.get("home", ""), sp.get("away", "")
        sc_direct = 0.5 * (sim(gh, sh) + sim(ga, sa))
        sc_swap = 0.5 * (sim(gh, sa) + sim(ga, sh))
        if sc_direct > best_score:
            best_score = sc_direct
            best_row = sp
            best_swapped = False
        if sc_swap > best_score:
            best_score = sc_swap
            best_row = sp
            best_swapped = True

    bm_tl = ffloat(goka_game.get("bm_total_line"))
    bm_hp = ffloat(goka_game.get("bm_home_prob"))

    if best_row is not None and best_score >= 0.62:
        row = dict(best_row)
        if best_swapped:
            row["home"], row["away"] = row.get("away", ""), row.get("home", "")
            row["home_id"], row["away_id"] = row.get("away_id", ""), row.get("home_id", "")
            row["exp_home"], row["exp_away"] = row.get("exp_away"), row.get("exp_home")
            if ffloat(row.get("home_prob")) is not None:
                row["home_prob"] = 1.0 - ffloat(row.get("home_prob"))
        # Prefer live GokaBet bookmaker total_line & home_prob if available
        if bm_tl is not None:
            row["total_line"] = bm_tl
            # If ScoreProb expected scores were missing, derive from live GokaBet line
            if ffloat(row.get("exp_home")) is None or ffloat(row.get("exp_away")) is None:
                hp = bm_hp if bm_hp is not None else (ffloat(row.get("home_prob"), 0.55))
                hp_c = min(0.95, max(0.05, hp))
                spread = 5.5 * math.log(hp_c / (1.0 - hp_c))
                row["exp_home"] = 0.5 * (bm_tl + spread)
                row["exp_away"] = 0.5 * (bm_tl - spread)
        if bm_hp is not None:
            row["home_prob"] = bm_hp
        return row, (ffloat(row.get("exp_home")) is not None)

    # Fallback: match league & team IDs individually from history + derive exp_h/exp_a from GokaBet line
    best_hid = ""
    best_hs = 0.0
    for nm, tid in team_name_to_id.items():
        sc = sim(gh, nm)
        if sc > best_hs:
            best_hs, best_hid = sc, tid
    best_aid = ""
    best_as = 0.0
    for nm, tid in team_name_to_id.items():
        sc = sim(ga, nm)
        if sc > best_as:
            best_as, best_aid = sc, tid
    best_lid = ""
    best_ls = 0.0
    g_lg_str = f"{goka_game.get('region', '')} {goka_game.get('competition', '')}"
    for nm, lid in league_name_to_id.items():
        sc = sim(g_lg_str, nm)
        if sc > best_ls:
            best_ls, best_lid = sc, lid

    exp_h = exp_a = None
    if bm_tl is not None:
        hp = bm_hp if bm_hp is not None else 0.55
        # Convert win prob to approximate point spread (~12 pts per logit unit)
        hp_c = min(0.95, max(0.05, hp))
        spread = 5.5 * math.log(hp_c / (1.0 - hp_c))
        exp_h = 0.5 * (bm_tl + spread)
        exp_a = 0.5 * (bm_tl - spread)

    row = {
        "ts": gts,
        "country": goka_game.get("region", ""),
        "league": goka_game.get("competition", ""),
        "league_id": best_lid if best_ls >= 0.55 else f"goka_{goka_game.get('competition', '')}",
        "home_id": best_hid if best_hs >= 0.72 else f"goka_h_{gh}",
        "away_id": best_aid if best_as >= 0.72 else f"goka_a_{ga}",
        "home": gh,
        "away": ga,
        "exp_home": exp_h,
        "exp_away": exp_a,
        "home_prob": bm_hp,
        "total_line": bm_tl,
        "over_prob": 0.50,
    }
    return row, (bm_tl is not None)


def main():
    hist = load_csv(HIST_CSV)
    sp_up = load_csv(UPCOMING_CSV)
    goka_rows = load_csv(GOKA_CSV)
    if not hist:
        raise SystemExit(f"Missing {HIST_CSV}")
    if not goka_rows:
        raise SystemExit(f"Missing {GOKA_CSV}. Run fetch_gokabet_bb_lines.py first.")

    os.makedirs(MODELS_DIR, exist_ok=True)
    (
        fb,
        q1_X, q1_meta, q1_min,
        h1_X, h1_meta, h1_min,
        team_name_to_id, league_name_to_id,
    ) = build_training_arrays(hist)

    import sys
    predict_only = "--predict-only" in sys.argv
    models = {}
    if predict_only:
        import json as _json
        print("Loading saved production AutoGluon models (--predict-only)...", flush=True)
        for mkt, lines in [("Q1", Q1_BOOK_LINES), ("H1", H1_BOOK_LINES)]:
            for t in lines:
                prod_dir = os.path.join(MODELS_DIR, f"{mkt}_{t}p")
                if os.path.exists(prod_dir):
                    pred_m = TabularPredictor.load(prod_dir)
                    cal_m = None
                    cal_path = os.path.join(prod_dir, "platt_cal.json")
                    if os.path.exists(cal_path):
                        with open(cal_path, "r", encoding="utf-8") as _f:
                            cd = _json.load(_f)
                        cal_m = LogisticRegression()
                        cal_m.classes_ = np.array([0, 1])
                        cal_m.coef_ = np.array([[cd["coef"]]])
                        cal_m.intercept_ = np.array([cd["intercept"]])
                    models[(mkt, t)] = (pred_m, cal_m)
    else:
        print("=" * 108)
        print(f"AUTOGLUON TABULAR (5-Fold Bagged Ensemble) — STRICT 80/20 CHRONOLOGICAL OOS EVALUATION")
        print(f"Q1 4-Quarter Games: {len(q1_min)} | H1 Games: {len(h1_min)}")
        print("=" * 108, flush=True)

        for t in Q1_BOOK_LINES:
            tag = f"Q1_{t}p"
            m = fit_ag_line(tag, "q1", t, q1_X, q1_meta, q1_min, time_limit=28)
            if m is not None:
                models[("Q1", t)] = m

        for t in H1_BOOK_LINES:
            tag = f"H1_{t}p"
            m = fit_ag_line(tag, "h1", t, h1_X, h1_meta, h1_min, time_limit=28)
            if m is not None:
                models[("H1", t)] = m

    # Group GokaBet lines by game_id and extract features once per game
    by_game = {}
    for r in goka_rows:
        gid = r["goka_game_id"]
        if gid not in by_game:
            by_game[gid] = {"info": r, "lines": []}
        by_game[gid]["lines"].append(r)

    scored_rows = []
    matched_sp = 0
    matched_fb = 0
    for gid, obj in by_game.items():
        info = obj["info"]
        feat_row, is_sp = match_goka_to_scoreprob(info, sp_up, team_name_to_id, league_name_to_id)
        if is_sp:
            matched_sp += 1
        else:
            matched_fb += 1

        base_f, meta = fb.extract(feat_row)
        X_one = np.array([base_f], dtype=np.float64)

        for lr in obj["lines"]:
            mkt = lr["market"]
            line = int(float(lr["line"]))
            if (mkt, line) not in models:
                continue

            mkey = "q1" if mkt == "Q1" else "h1"
            X_line = add_threshold_priors(X_one, [meta], mkey, line)
            df_one = pd.DataFrame(X_line, columns=ALL_COLS)
            pred_m, cal_m = models[(mkt, line)]
            p_yes_raw = float(pred_m.predict_proba(df_one)[1].iloc[0])
            p_yes = float(apply_platt(cal_m, np.array([p_yes_raw]))[0])
            p_no = 1.0 - p_yes

            yes_o = ffloat(lr.get("yes_odds"))
            no_o = ffloat(lr.get("no_odds"))

            # De-vigged fair bookmaker prob
            if yes_o and no_o and yes_o > 1.0 and no_o > 1.0:
                iy, ino = 1.0 / yes_o, 1.0 / no_o
                fair_yes = iy / (iy + ino)
                fair_no = 1.0 - fair_yes
            else:
                fair_yes = (1.0 / yes_o) if (yes_o and yes_o > 1.0) else None
                fair_no = (1.0 / no_o) if (no_o and no_o > 1.0) else None

            for side, p_side, odds, fair_p in [
                ("YES", p_yes, yes_o, fair_yes),
                ("NO", p_no, no_o, fair_no),
            ]:
                if odds is None or odds <= 1.01:
                    continue
                ev = p_side * odds - 1.0
                edge = (p_side - fair_p) if fair_p is not None else (p_side - 1.0 / odds)
                scored_rows.append({
                    "kickoff_wat": info["kickoff_wat"],
                    "region": info["region"],
                    "competition": info["competition"],
                    "home": info["home"],
                    "away": info["away"],
                    "market": f"{mkt} Both Teams {line}+",
                    "side": side,
                    "book_odds": round(odds, 3),
                    "model_prob": round(p_side, 4),
                    "fair_book_prob": round(fair_p, 4) if fair_p is not None else "",
                    "edge_pct": round(edge * 100.0, 2),
                    "ev_pct": round(ev * 100.0, 2),
                    "bm_total_line": info.get("bm_total_line", ""),
                    "h_gp": int(base_f[45]),
                    "a_gp": int(base_f[46]),
                    "pred_q1_h": round(meta["mu_q1_h"], 1),
                    "pred_q1_a": round(meta["mu_q1_a"], 1),
                    "pred_h1_h": round(meta["mu_h1_h"], 1),
                    "pred_h1_a": round(meta["mu_h1_a"], 1),
                    "data_match": "scoreprob+goka" if is_sp else "goka_only",
                })

    scored_rows.sort(key=lambda r: r["ev_pct"], reverse=True)
    if scored_rows:
        with open(OUT_EV_CSV, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(scored_rows[0].keys()))
            w.writeheader()
            w.writerows(scored_rows)

    print(f"\nMatched {matched_sp}/{len(by_game)} GokaBet games to ScoreProb+Bookmaker lines.")
    print(f"Saved {len(scored_rows)} scored Yes/No bookmaker bets -> {OUT_EV_CSV}")

    # Save upgraded high-quality picks CSVs:
    # - No cold-start teams: min(h_gp, a_gp) >= 1
    # - Calibrated EV >= +5%, Odds >= 1.75 (up to 4.00), Model prob >= 50%
    # - Proven markets only: Q1 25+ (and Q1 22+ if EV>=10%), H1 40+, H1 50+
    q1_picks = [
        r for r in scored_rows
        if r["data_match"] == "scoreprob+goka"
        and min(r["h_gp"], r["a_gp"]) >= 1
        and 1.75 <= r["book_odds"] <= 4.00
        and r["model_prob"] >= 0.50
        and (
            (r["market"] == "Q1 Both Teams 25+" and r["ev_pct"] >= 5.0)
            or (r["market"] == "Q1 Both Teams 22+" and r["ev_pct"] >= 10.0)
        )
    ]
    h1_picks = [
        r for r in scored_rows
        if r["data_match"] == "scoreprob+goka"
        and min(r["h_gp"], r["a_gp"]) >= 1
        and 1.75 <= r["book_odds"] <= 4.00
        and r["model_prob"] >= 0.50
        and r["market"] in ("H1 Both Teams 40+", "H1 Both Teams 50+")
        and r["ev_pct"] >= 5.0
    ]
    for path, rows in [(OUT_PICKS_Q1, q1_picks), (OUT_PICKS_H1, h1_picks)]:
        if rows:
            with open(path, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)
        elif scored_rows:
            with open(path, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(scored_rows[0].keys()))
                w.writeheader()
    print(f"Saved {len(q1_picks)} upgraded Q1 picks -> {OUT_PICKS_Q1}")
    print(f"Saved {len(h1_picks)} upgraded H1 picks -> {OUT_PICKS_H1}")

    # Filter realistic value picks: odds between 1.75 and 4.00, min_gp >= 1, calibrated EV >= +5%
    quality_ev = [
        r for r in (h1_picks + q1_picks)
    ]
    quality_ev.sort(key=lambda r: r["ev_pct"], reverse=True)
    print(f"\nTOP 20 UPGRADED VALUE (+EV) PICKS (min_gp>=1, Odds 1.75-4.00, Calibrated EV>=+5%): [{len(quality_ev)} found]")
    print("-" * 116)
    for r in quality_ev[:20]:
        print(
            f"  {r['kickoff_wat']} | {r['region'][:10]:10s} - {r['competition'][:18]:18s} | "
            f"{r['home'][:16]:16s} vs {r['away'][:16]:16s} | "
            f"{r['market']:18s} {r['side']:3s} @{r['book_odds']:4.2f} | "
            f"Mod={r['model_prob']*100:4.1f}% vs Bk={r['fair_book_prob']*100:4.1f}% | EV={r['ev_pct']:+5.1f}%"
        )

    # Also show highest-confidence picks (Model >= 80%, Odds >= 1.15, EV > 0%)
    safe_ev = [
        r for r in scored_rows
        if r["data_match"] == "scoreprob+goka"
        and r["model_prob"] >= 0.80
        and r["book_odds"] >= 1.15
        and r["ev_pct"] > 0.0
    ]
    safe_ev.sort(key=lambda r: (r["model_prob"], r["ev_pct"]), reverse=True)
    print(f"\nTOP 15 HIGH-CONFIDENCE +EV PICKS (Model>=80%, Odds>=1.15, EV>0%): [{len(safe_ev)} found]")
    print("-" * 116)
    for r in safe_ev[:15]:
        print(
            f"  {r['kickoff_wat']} | {r['region'][:10]:10s} - {r['competition'][:18]:18s} | "
            f"{r['home'][:16]:16s} vs {r['away'][:16]:16s} | "
            f"{r['market']:18s} {r['side']:3s} @{r['book_odds']:4.2f} | "
            f"Mod={r['model_prob']*100:4.1f}% vs Bk={r['fair_book_prob']*100:4.1f}% | EV={r['ev_pct']:+5.1f}%"
        )


if __name__ == "__main__":
    main()
