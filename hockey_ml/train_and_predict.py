"""
Zero-lookahead Ice Hockey ML Trainer & Live Predictor.
Trains LogisticRegression + HistGradientBoosting + RandomForest Ensemble on 2019-2024 NHL games
and evaluates strictly out-of-sample on 2024-2027 games for:
  1. Anybody Win (Double Chance 12 — Regulation Finish, No OT/SO)
  2. Home Winner (incl. OT/SO)
  3. Over 5.5 Regulation Goals

Then predicts upcoming NHL fixtures using the trained ensemble.
"""

import json
import math
import os
import urllib.request
from collections import defaultdict
from datetime import datetime

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DIR = os.path.dirname(os.path.abspath(__file__))
JSON_PATH = os.path.join(DIR, "nhl_games.json")

FACT = [math.factorial(i) for i in range(15)]

def pois_vec(lam: float):
    lam = max(0.2, min(10.0, lam))
    e = math.exp(-lam)
    return [e * (lam ** k) / FACT[k] for k in range(14)]


FEATURE_NAMES = [
    "h_lam", "a_lam", "tot_lam", "lam_gap", "lam_ratio",
    "p_12_pois", "p_home_pois", "p_o55_pois",
    "h_gf_s", "h_ga_s", "a_gf_s", "a_ga_s",
    "h_gd_l", "a_gd_l", "gd_gap",
    "h_ot_r", "a_ot_r", "avg_ot_r", "max_ot_r",
    "h_blow_r", "a_blow_r",
    "h_rest", "a_rest", "either_b2b", "h2h_ot_r",
]


def build_feature_matrix(games):
    PRIOR_K = 10.0
    AVG_H, AVG_A, AVG_OT, AVG_BLOW = 3.10, 2.80, 0.22, 0.56
    DEC_S, DEC_L = 0.88, 0.96

    gf_h = defaultdict(float); ga_h = defaultdict(float); n_h = defaultdict(float)
    gf_a = defaultdict(float); ga_a = defaultdict(float); n_a = defaultdict(float)
    gf_s = defaultdict(float); ga_s = defaultdict(float); n_s = defaultdict(float)
    gf_l = defaultdict(float); ga_l = defaultdict(float); n_l = defaultdict(float)
    ot_c = defaultdict(float); ot_n = defaultdict(float)
    bl_c = defaultdict(float); bl_n = defaultdict(float)
    h2h_ot = defaultdict(float); h2h_n = defaultdict(float)
    last_dt = {}
    gp = defaultdict(int)

    def make_feats(h, a, d_obj):
        h_rest = min(7, (d_obj - last_dt[h]).days) if h in last_dt else 3
        a_rest = min(7, (d_obj - last_dt[a]).days) if a in last_dt else 3
        either_b2b = 1.0 if (h_rest == 1 or a_rest == 1) else 0.0

        h_att = (gf_h[h] + PRIOR_K * AVG_H) / (n_h[h] + PRIOR_K)
        a_def = (ga_a[a] + PRIOR_K * AVG_H) / (n_a[a] + PRIOR_K)
        a_att = (gf_a[a] + PRIOR_K * AVG_A) / (n_a[a] + PRIOR_K)
        h_def = (ga_h[h] + PRIOR_K * AVG_A) / (n_h[h] + PRIOR_K)

        h_lam = h_att * a_def / AVG_H
        a_lam = a_att * h_def / AVG_A
        if h_rest == 1 and a_rest >= 2:
            h_lam *= 0.94; a_lam *= 1.05
        elif a_rest == 1 and h_rest >= 2:
            a_lam *= 0.94; h_lam *= 1.05

        tot_lam = h_lam + a_lam
        lam_gap = abs(h_lam - a_lam)
        lam_ratio = max(h_lam, a_lam) / max(0.5, min(h_lam, a_lam))

        ph, pa = pois_vec(h_lam), pois_vec(a_lam)
        p_draw = sum(ph[k] * pa[k] for k in range(14))
        p_12 = 1.0 - p_draw
        p_home = sum(ph[i] * pa[j] for i in range(14) for j in range(i)) + 0.5 * p_draw
        p_o55 = sum(ph[i] * pa[j] for i in range(14) for j in range(14) if i + j >= 6)

        h_gf_sv = (gf_s[h] + 5.0 * 2.95) / (n_s[h] + 5.0)
        h_ga_sv = (ga_s[h] + 5.0 * 2.95) / (n_s[h] + 5.0)
        a_gf_sv = (gf_s[a] + 5.0 * 2.95) / (n_s[a] + 5.0)
        a_ga_sv = (ga_s[a] + 5.0 * 2.95) / (n_s[a] + 5.0)

        h_gd_l = (gf_l[h] - ga_l[h]) / (n_l[h] + 10.0)
        a_gd_l = (gf_l[a] - ga_l[a]) / (n_l[a] + 10.0)
        gd_gap = abs(h_gd_l - a_gd_l)

        h_ot_r = (ot_c[h] + 12.0 * AVG_OT) / (ot_n[h] + 12.0)
        a_ot_r = (ot_c[a] + 12.0 * AVG_OT) / (ot_n[a] + 12.0)
        h_bl_r = (bl_c[h] + 10.0 * AVG_BLOW) / (bl_n[h] + 10.0)
        a_bl_r = (bl_c[a] + 10.0 * AVG_BLOW) / (bl_n[a] + 10.0)

        pair = tuple(sorted((h, a)))
        h2h_r = (h2h_ot[pair] + 4.0 * AVG_OT) / (h2h_n[pair] + 4.0)

        return [
            h_lam, a_lam, tot_lam, lam_gap, lam_ratio,
            p_12, p_home, p_o55,
            h_gf_sv, h_ga_sv, a_gf_sv, a_ga_sv,
            h_gd_l, a_gd_l, gd_gap,
            h_ot_r, a_ot_r, 0.5 * (h_ot_r + a_ot_r), max(h_ot_r, a_ot_r),
            h_bl_r, a_bl_r,
            float(h_rest), float(a_rest), either_b2b, h2h_r,
        ]

    X_rows, meta = [], []
    for g in games:
        h, a = g["home"], g["away"]
        d_obj = datetime.strptime(g["date"], "%Y-%m-%d").date()
        if gp[h] >= 8 and gp[a] >= 8:
            X_rows.append(make_feats(h, a, d_obj))
            meta.append(g)

        # Update rolling states AFTER match
        rh, ra = g["reg_h"], g["reg_a"]
        is_ot = 0.0 if g["is_reg"] == 1 else 1.0
        is_blow = 1.0 if abs(rh - ra) >= 2 else 0.0

        gf_h[h] = gf_h[h]*DEC_L + rh; ga_h[h] = ga_h[h]*DEC_L + ra; n_h[h] = n_h[h]*DEC_L + 1.0
        gf_a[a] = gf_a[a]*DEC_L + ra; ga_a[a] = ga_a[a]*DEC_L + rh; n_a[a] = n_a[a]*DEC_L + 1.0
        for tm, gf, ga in ((h, rh, ra), (a, ra, rh)):
            gf_s[tm] = gf_s[tm]*DEC_S + gf; ga_s[tm] = ga_s[tm]*DEC_S + ga; n_s[tm] = n_s[tm]*DEC_S + 1.0
            gf_l[tm] = gf_l[tm]*DEC_L + gf; ga_l[tm] = ga_l[tm]*DEC_L + ga; n_l[tm] = n_l[tm]*DEC_L + 1.0
            ot_c[tm] = ot_c[tm]*DEC_L + is_ot; ot_n[tm] = ot_n[tm]*DEC_L + 1.0
            bl_c[tm] = bl_c[tm]*DEC_L + is_blow; bl_n[tm] = bl_n[tm]*DEC_L + 1.0
            last_dt[tm] = d_obj
            gp[tm] += 1
        pair = tuple(sorted((h, a)))
        h2h_ot[pair] += is_ot; h2h_n[pair] += 1.0

    return np.array(X_rows, dtype=np.float64), meta, make_feats


def train_and_eval(X_tr, y_tr, X_te, y_te, target_name):
    models = {
        "LogReg": make_pipeline(StandardScaler(), LogisticRegression(C=0.2, max_iter=1000)),
        "HistGBM": HistGradientBoostingClassifier(max_depth=3, learning_rate=0.03, max_iter=120, min_samples_leaf=40, l2_regularization=2.0, random_state=42),
        "RandForest": RandomForestClassifier(n_estimators=200, max_depth=5, min_samples_leaf=30, random_state=42, n_jobs=-1),
    }
    preds = {}
    print(f"\n==================== TARGET: {target_name} ====================")
    print(f"  Train Base Rate: {100*y_tr.mean():.2f}% (N={len(y_tr)}) | OOS Test Base Rate: {100*y_te.mean():.2f}% (N={len(y_te)})")
    for name, mdl in models.items():
        mdl.fit(X_tr, y_tr)
        p = mdl.predict_proba(X_te)[:, 1]
        preds[name] = p
        auc = roc_auc_score(y_te, p)
        brier = brier_score_loss(y_te, p)
        print(f"  {name:<12} | OOS ROC-AUC: {auc:.4f} | Brier: {brier:.4f}")

    ens_p = (preds["LogReg"] + preds["HistGBM"] + preds["RandForest"]) / 3.0
    print(f"  {'ENSEMBLE':<12} | OOS ROC-AUC: {roc_auc_score(y_te, ens_p):.4f} | Brier: {brier_score_loss(y_te, ens_p):.4f}")

    # Evaluate OOS Precision at Top Confidence Buckets
    order = np.argsort(-ens_p)
    print("\n  OOS ENSEMBLE CONFIDENCE CURVE (Sorted Highest Predicted Probability First):")
    for frac_label, frac in [("Top 100% (All)", 1.0), ("Top 50%", 0.50), ("Top 25%", 0.25), ("Top 10%", 0.10), ("Top 5%", 0.05)]:
        k = max(1, int(len(y_te) * frac))
        idx = order[:k]
        acc = 100.0 * y_te[idx].mean()
        avg_p = 100.0 * ens_p[idx].mean()
        print(f"    {frac_label:<16} | N={k:>4} | Actual OOS Hit Rate: {acc:5.1f}% | Avg Pred P: {avg_p:5.1f}% | Lift: {acc - 100*y_te.mean():+5.1f}%")

    return models


def predict_upcoming(models_12, models_hw, models_o55, make_feats):
    url = "https://api-web.nhle.com/v1/schedule/now"
    d = json.loads(urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=15).read().decode())
    upcoming = []
    for day in (d.get("gameWeek") or [])[:3]:
        dt = day.get("date")
        d_obj = datetime.strptime(dt, "%Y-%m-%d").date()
        for g in day.get("games") or []:
            if g.get("gameState") in ("FUT", "PRE"):
                h = g["homeTeam"]["abbrev"]
                a = g["awayTeam"]["abbrev"]
                x = np.array([make_feats(h, a, d_obj)], dtype=np.float64)
                p12 = sum(m.predict_proba(x)[0, 1] for m in models_12.values()) / 3.0
                phw = sum(m.predict_proba(x)[0, 1] for m in models_hw.values()) / 3.0
                po55 = sum(m.predict_proba(x)[0, 1] for m in models_o55.values()) / 3.0
                upcoming.append((dt, h, a, p12, phw, po55))
    upcoming.sort(key=lambda r: -r[3])
    print(f"\n=== LIVE UPCOMING NHL ML PREDICTIONS (Next 3 Days, N={len(upcoming)}) ===")
    print(f"  {'Date':<10} | {'Match':<12} | {'ML P(12)':>9} | {'ML P(HomeW)':>11} | {'ML P(O5.5)':>10}")
    print("  " + "-" * 64)
    for dt, h, a, p12, phw, po55 in upcoming[:15]:
        print(f"  {dt:<10} | {h} vs {a:<6} | {100*p12:8.1f}% | {100*phw:10.1f}% | {100*po55:9.1f}%")


def main():
    games = json.load(open(JSON_PATH, encoding="utf-8"))
    X, meta, make_feats = build_feature_matrix(games)
    tr_mask = np.array([g["season"] < "20242025" for g in meta])
    te_mask = ~tr_mask

    X_tr, X_te = X[tr_mask], X[te_mask]
    y12_tr = np.array([g["is_reg"] for g in meta])[tr_mask]
    y12_te = np.array([g["is_reg"] for g in meta])[te_mask]

    yhw_tr = np.array([1 if g["hs"] > g["as"] else 0 for g in meta])[tr_mask]
    yhw_te = np.array([1 if g["hs"] > g["as"] else 0 for g in meta])[te_mask]

    yo55_tr = np.array([1 if (g["reg_h"] + g["reg_a"]) >= 6 else 0 for g in meta])[tr_mask]
    yo55_te = np.array([1 if (g["reg_h"] + g["reg_a"]) >= 6 else 0 for g in meta])[te_mask]

    m12 = train_and_eval(X_tr, y12_tr, X_te, y12_te, "ANYBODY WIN (12 — NO OT/SO IN 60 MINS)")
    mhw = train_and_eval(X_tr, yhw_tr, X_te, yhw_te, "HOME WINNER (INCL. OT/SO)")
    mo55 = train_and_eval(X_tr, yo55_tr, X_te, yo55_te, "OVER 5.5 REGULATION GOALS")

    predict_upcoming(m12, mhw, mo55, make_feats)


if __name__ == "__main__":
    main()
