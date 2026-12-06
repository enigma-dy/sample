"""
Worldwide Basketball ML Pipeline:
  1) 1st Quarter — Both Teams At Least X Points  (min(home_q1, away_q1) >= X)
  2) 1st Half    — Both Teams At Least Y Points  (min(home_h1, away_h1) >= Y)

Uses scoreprob.com historical quarter/half scores + pre-match expected scores.
Strictly chronological zero-lookahead feature engineering -> 3-Model ML Ensemble
(HistGradientBoosting + LogisticRegression + RandomForest) -> Strict OOS Evaluation ->
Upcoming Worldwide Predictions CSV.
"""

import csv
import datetime
import math
import os
from collections import defaultdict

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DIR = os.path.dirname(os.path.abspath(__file__))
HIST_CSV = os.path.join(DIR, "scoreprob_bb_quarters.csv")
UPCOMING_CSV = os.path.join(DIR, "scoreprob_bb_upcoming.csv")
OUT_PRED_CSV = os.path.join(DIR, "predictions_q1_h1_both_teams.csv")

Q1_THRESHOLDS = [12, 14, 15, 16, 18, 20]
H1_THRESHOLDS = [25, 28, 30, 32, 35, 38, 40]


def norm_cdf(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def ffloat(val, default=None):
    if val is None or val == "":
        return default
    try:
        return float(val)
    except Exception:
        return default


def load_csv(path):
    if not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def is_12m_league(league: str = "", country: str = "") -> float:
    """Return 1.0 for 12-minute quarter leagues (NBA, G League, CBA, PBA), else 0.0."""
    txt = f"{country or ''} {league or ''}".lower()
    if any(k in txt for k in ("nba", "g league", "g-league", "china cba", "cba", "pba", "philippines pba")):
        if "wnba" not in txt and "women" not in txt and "wom" not in txt and "wcba" not in txt:
            return 1.0
    return 0.0


class ZeroLookaheadFeatureBuilder:
    """Maintains strictly historical league & team rolling stats."""

    def __init__(self):
        self.decay = 0.85
        self.lg_q1_sum = defaultdict(float)
        self.lg_q1_sq = defaultdict(float)
        self.lg_q1_sh = defaultdict(float)
        self.lg_q1_n = defaultdict(float)

        self.lg_h1_sum = defaultdict(float)
        self.lg_h1_sq = defaultdict(float)
        self.lg_h1_sh = defaultdict(float)
        self.lg_h1_n = defaultdict(float)

        self.tm_q1_for = defaultdict(float)
        self.tm_q1_ag = defaultdict(float)
        self.tm_q1_sq = defaultdict(float)
        self.tm_q1_n = defaultdict(float)

        self.tm_h1_for = defaultdict(float)
        self.tm_h1_ag = defaultdict(float)
        self.tm_h1_sq = defaultdict(float)
        self.tm_h1_n = defaultdict(float)

        self.tm_gp = defaultdict(int)
        self.tm_last_ts = {}

        # Global priors
        self.g_q1 = 19.5
        self.g_q1_std = 5.2
        self.g_q1_share = 0.245
        self.g_h1 = 39.0
        self.g_h1_std = 7.8
        self.g_h1_share = 0.495

    def _league_stats(self, lid, is_12m=0.0):
        g_q1 = 26.5 if is_12m >= 0.5 else self.g_q1
        g_h1 = 53.0 if is_12m >= 0.5 else self.g_h1

        nq = self.lg_q1_n[lid]
        pq = 8.0
        lq1 = (self.lg_q1_sum[lid] + pq * g_q1) / (nq + pq)
        lq1_sh = (self.lg_q1_sh[lid] + pq * self.g_q1_share) / (nq + pq)
        if nq >= 4:
            var_q = max(4.0, (self.lg_q1_sq[lid] / nq) - (self.lg_q1_sum[lid] / nq) ** 2)
            lq1_std = math.sqrt((nq * var_q + pq * (self.g_q1_std ** 2)) / (nq + pq))
        else:
            lq1_std = self.g_q1_std

        nh = self.lg_h1_n[lid]
        ph = 8.0
        lh1 = (self.lg_h1_sum[lid] + ph * g_h1) / (nh + ph)
        lh1_sh = (self.lg_h1_sh[lid] + ph * self.g_h1_share) / (nh + ph)
        if nh >= 4:
            var_h = max(9.0, (self.lg_h1_sq[lid] / nh) - (self.lg_h1_sum[lid] / nh) ** 2)
            lh1_std = math.sqrt((nh * var_h + ph * (self.g_h1_std ** 2)) / (nh + ph))
        else:
            lh1_std = self.g_h1_std

        return lq1, lq1_std, lq1_sh, nq, lh1, lh1_std, lh1_sh, nh

    def extract(self, row):
        lid = row.get("league_id") or row.get("league") or "unk"
        hid = row.get("home_id") or row.get("home") or "h"
        aid = row.get("away_id") or row.get("away") or "a"
        ts = int(ffloat(row.get("ts"), 0))
        is_12m = is_12m_league(row.get("league", ""), row.get("country", ""))

        lq1, lq1_std, lq1_sh, nq, lh1, lh1_std, lh1_sh, nh = self._league_stats(lid, is_12m=is_12m)

        # Pre-match ScoreProb expectations (fall back to league prior if missing)
        fallback_tot = lh1 / max(0.35, lh1_sh) * 2.0
        exp_h = ffloat(row.get("exp_home"), fallback_tot * 0.515)
        exp_a = ffloat(row.get("exp_away"), fallback_tot * 0.485)
        has_exp = 1.0 if (ffloat(row.get("exp_home")) is not None and ffloat(row.get("exp_away")) is not None) else 0.0
        exp_tot = exp_h + exp_a
        exp_min = min(exp_h, exp_a)
        exp_max = max(exp_h, exp_a)
        exp_diff = abs(exp_h - exp_a)
        home_prob = ffloat(row.get("home_prob"), 0.55)
        min_wp = min(home_prob, 1.0 - home_prob)
        tl = ffloat(row.get("total_line"), exp_tot)
        o_prob = ffloat(row.get("over_prob"), 0.50)

        # Team rolling EWMA shrunk toward league prior
        k_tm = 4.0
        hq1_f = (self.tm_q1_for[hid] + k_tm * lq1) / (self.tm_q1_n[hid] + k_tm)
        hq1_a = (self.tm_q1_ag[hid] + k_tm * lq1) / (self.tm_q1_n[hid] + k_tm)
        aq1_f = (self.tm_q1_for[aid] + k_tm * lq1) / (self.tm_q1_n[aid] + k_tm)
        aq1_a = (self.tm_q1_ag[aid] + k_tm * lq1) / (self.tm_q1_n[aid] + k_tm)

        hh1_f = (self.tm_h1_for[hid] + k_tm * lh1) / (self.tm_h1_n[hid] + k_tm)
        hh1_a = (self.tm_h1_ag[hid] + k_tm * lh1) / (self.tm_h1_n[hid] + k_tm)
        ah1_f = (self.tm_h1_for[aid] + k_tm * lh1) / (self.tm_h1_n[aid] + k_tm)
        ah1_a = (self.tm_h1_ag[aid] + k_tm * lh1) / (self.tm_h1_n[aid] + k_tm)

        # Matchup estimates from ScoreProb vs Team rolling form
        sp_q1_h = exp_h * lq1_sh
        sp_q1_a = exp_a * lq1_sh
        tm_q1_h = 0.5 * (hq1_f + aq1_a)
        tm_q1_a = 0.5 * (aq1_f + hq1_a)
        mu_q1_h = 0.65 * sp_q1_h + 0.35 * tm_q1_h
        mu_q1_a = 0.65 * sp_q1_a + 0.35 * tm_q1_a

        sp_h1_h = exp_h * lh1_sh
        sp_h1_a = exp_a * lh1_sh
        tm_h1_h = 0.5 * (hh1_f + ah1_a)
        tm_h1_a = 0.5 * (ah1_f + hh1_a)
        mu_h1_h = 0.65 * sp_h1_h + 0.35 * tm_h1_h
        mu_h1_a = 0.65 * sp_h1_a + 0.35 * tm_h1_a

        # Rest days
        h_rest = min(14.0, max(0.0, (ts - self.tm_last_ts[hid]) / 86400.0)) if (hid in self.tm_last_ts and ts > 0) else 5.0
        a_rest = min(14.0, max(0.0, (ts - self.tm_last_ts[aid]) / 86400.0)) if (aid in self.tm_last_ts and ts > 0) else 5.0

        base_feats = [
            has_exp, exp_h, exp_a, exp_min, exp_max, exp_tot, exp_diff,
            home_prob, min_wp, tl, o_prob,
            lq1, lq1_std, lq1_sh, math.log1p(nq),
            lh1, lh1_std, lh1_sh, math.log1p(nh),
            hq1_f, hq1_a, aq1_f, aq1_a,
            hh1_f, hh1_a, ah1_f, ah1_a,
            sp_q1_h, sp_q1_a, min(sp_q1_h, sp_q1_a),
            tm_q1_h, tm_q1_a, min(tm_q1_h, tm_q1_a),
            mu_q1_h, mu_q1_a, min(mu_q1_h, mu_q1_a),
            sp_h1_h, sp_h1_a, min(sp_h1_h, sp_h1_a),
            tm_h1_h, tm_h1_a, min(tm_h1_h, tm_h1_a),
            mu_h1_h, mu_h1_a, min(mu_h1_h, mu_h1_a),
            float(min(30, self.tm_gp[hid])), float(min(30, self.tm_gp[aid])),
            h_rest, a_rest,
            is_12m, float(min(30, self.tm_gp[hid], self.tm_gp[aid])),
        ]
        meta = {
            "mu_q1_h": mu_q1_h, "mu_q1_a": mu_q1_a, "sig_q1": lq1_std,
            "mu_h1_h": mu_h1_h, "mu_h1_a": mu_h1_a, "sig_h1": lh1_std,
        }
        return base_feats, meta

    def update(self, row):
        lid = row.get("league_id") or row.get("league") or "unk"
        hid = row.get("home_id") or row.get("home") or "h"
        aid = row.get("away_id") or row.get("away") or "a"
        ts = int(ffloat(row.get("ts"), 0))
        hs = ffloat(row.get("home_score"), 0.0)
        as_ = ffloat(row.get("away_score"), 0.0)
        has_4q = int(ffloat(row.get("has_4q"), 0))

        if has_4q == 1:
            hq1 = ffloat(row.get("home_q1"))
            aq1 = ffloat(row.get("away_q1"))
            # Guard against 2-half games (e.g., NCAA Men's) where q1 == 0 for both teams
            if hq1 is not None and aq1 is not None and (hq1 + aq1) > 0:
                self.lg_q1_sum[lid] += hq1 + aq1
                self.lg_q1_sq[lid] += hq1 * hq1 + aq1 * aq1
                if hs > 20 and as_ > 20:
                    self.lg_q1_sh[lid] += (hq1 / hs) + (aq1 / as_)
                else:
                    self.lg_q1_sh[lid] += 2.0 * self.g_q1_share
                self.lg_q1_n[lid] += 2.0

                d = self.decay
                self.tm_q1_for[hid] = self.tm_q1_for[hid] * d + hq1
                self.tm_q1_ag[hid] = self.tm_q1_ag[hid] * d + aq1
                self.tm_q1_n[hid] = self.tm_q1_n[hid] * d + 1.0

                self.tm_q1_for[aid] = self.tm_q1_for[aid] * d + aq1
                self.tm_q1_ag[aid] = self.tm_q1_ag[aid] * d + hq1
                self.tm_q1_n[aid] = self.tm_q1_n[aid] * d + 1.0

        hh1 = ffloat(row.get("home_h1"))
        ah1 = ffloat(row.get("away_h1"))
        if hh1 is not None and ah1 is not None and hh1 > 0 and ah1 > 0:
            self.lg_h1_sum[lid] += hh1 + ah1
            self.lg_h1_sq[lid] += hh1 * hh1 + ah1 * ah1
            if hs > 20 and as_ > 20:
                self.lg_h1_sh[lid] += (hh1 / hs) + (ah1 / as_)
            else:
                self.lg_h1_sh[lid] += 2.0 * self.g_h1_share
            self.lg_h1_n[lid] += 2.0

            d = self.decay
            self.tm_h1_for[hid] = self.tm_h1_for[hid] * d + hh1
            self.tm_h1_ag[hid] = self.tm_h1_ag[hid] * d + ah1
            self.tm_h1_n[hid] = self.tm_h1_n[hid] * d + 1.0

            self.tm_h1_for[aid] = self.tm_h1_for[aid] * d + ah1
            self.tm_h1_ag[aid] = self.tm_h1_ag[aid] * d + hh1
            self.tm_h1_n[aid] = self.tm_h1_n[aid] * d + 1.0

        self.tm_gp[hid] += 1
        self.tm_gp[aid] += 1
        if ts > 0:
            self.tm_last_ts[hid] = ts
            self.tm_last_ts[aid] = ts


def add_threshold_priors(X_base, metas, market, thresh):
    """Append analytical normal-approx probability & z-scores for a specific threshold."""
    extra = []
    for m in metas:
        if market == "q1":
            mu_h, mu_a, sig = m["mu_q1_h"], m["mu_q1_a"], max(2.0, m["sig_q1"])
        else:
            mu_h, mu_a, sig = m["mu_h1_h"], m["mu_h1_a"], max(3.0, m["sig_h1"])
        zh = (mu_h - (thresh - 0.5)) / sig
        za = (mu_a - (thresh - 0.5)) / sig
        p_both = norm_cdf(zh) * norm_cdf(za)
        extra.append([zh, za, min(zh, za), p_both])
    return np.hstack([X_base, np.array(extra, dtype=np.float64)])


def fit_ensemble(X_tr, y_tr):
    hgb = HistGradientBoostingClassifier(
        max_depth=4, learning_rate=0.04, max_iter=200,
        min_samples_leaf=30, l2_regularization=2.0, random_state=42,
    )
    lr = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=1000, random_state=42))
    rf = RandomForestClassifier(
        n_estimators=200, max_depth=8, min_samples_leaf=20, n_jobs=-1, random_state=42,
    )
    hgb.fit(X_tr, y_tr)
    lr.fit(X_tr, y_tr)
    rf.fit(X_tr, y_tr)
    return (hgb, lr, rf)


def predict_ensemble(models, X):
    hgb, lr, rf = models
    p1 = hgb.predict_proba(X)[:, 1]
    p2 = lr.predict_proba(X)[:, 1]
    p3 = rf.predict_proba(X)[:, 1]
    return 0.45 * p1 + 0.30 * p2 + 0.25 * p3


def evaluate_market(name, X_base, metas, y_min_scores, thresholds):
    n = len(y_min_scores)
    split = int(n * 0.80)
    print(f"\n{'='*78}")
    print(f"MARKET: {name}  (Total={n}, Train={split}, OOS Test={n - split})")
    print(f"{'='*78}")
    print(f"{'Thresh':>7} | {'Base%':>6} | {'AUC':>6} | {'Brier':>6} | {'P>=70% (n)':>14} | {'P>=80% (n)':>14} | {'P>=85% (n)':>14}")
    print("-" * 78)

    full_models = {}
    for t in thresholds:
        y = (y_min_scores >= t).astype(int)
        if y[:split].sum() < 25 or (split - y[:split].sum()) < 25:
            continue
        if y[split:].sum() < 5 or ((n - split) - y[split:].sum()) < 5:
            continue

        X = add_threshold_priors(X_base, metas, "q1" if "Q1" in name else "h1", t)
        models = fit_ensemble(X[:split], y[:split])
        p_oos = predict_ensemble(models, X[split:])
        y_oos = y[split:]

        auc = roc_auc_score(y_oos, p_oos)
        brier = brier_score_loss(y_oos, p_oos)
        base = y_oos.mean() * 100.0

        tiers = []
        for cut in (0.70, 0.80, 0.85):
            mask = p_oos >= cut
            cnt = int(mask.sum())
            if cnt >= 5:
                hr = y_oos[mask].mean() * 100.0
                tiers.append(f"{hr:5.1f}% ({cnt:4d})")
            else:
                tiers.append(f"{'--':>6} ({cnt:4d})")

        print(f"{t:>5}+  | {base:5.1f}% | {auc:6.4f} | {brier:6.4f} | {tiers[0]:>14} | {tiers[1]:>14} | {tiers[2]:>14}")

        # Retrain on 100% of historical data for live predictions
        full_models[t] = fit_ensemble(X, y)

    return full_models


def main():
    hist = load_csv(HIST_CSV)
    upcoming = load_csv(UPCOMING_CSV)
    if not hist:
        raise SystemExit(f"No historical data found at {HIST_CSV}. Run scrape_scoreprob_quarters.py first.")

    # Ensure strict chronological ordering
    hist.sort(key=lambda r: (int(ffloat(r.get("ts"), 0)), r.get("date", ""), r.get("game_id", "")))

    fb = ZeroLookaheadFeatureBuilder()

    q1_X, q1_meta, q1_min = [], [], []
    h1_X, h1_meta, h1_min = [], [], []

    for row in hist:
        feats, meta = fb.extract(row)
        has_4q = int(ffloat(row.get("has_4q"), 0))
        if has_4q == 1:
            hq1 = ffloat(row.get("home_q1"))
            aq1 = ffloat(row.get("away_q1"))
            # Exclude 2-half games (NCAA Men's where q1=0 for both teams)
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

    q1_X = np.array(q1_X, dtype=np.float64)
    q1_min = np.array(q1_min, dtype=np.float64)
    h1_X = np.array(h1_X, dtype=np.float64)
    h1_min = np.array(h1_min, dtype=np.float64)

    q1_models = evaluate_market("Q1 Both Teams At Least X Points", q1_X, q1_meta, q1_min, Q1_THRESHOLDS)
    h1_models = evaluate_market("H1 (1st Half) Both Teams At Least Y Points", h1_X, h1_meta, h1_min, H1_THRESHOLDS)

    # Score upcoming games
    if not upcoming:
        print("\nNo upcoming games found to score.")
        return

    now_ts = datetime.datetime.now(datetime.timezone.utc).timestamp()
    future_up = [g for g in upcoming if int(ffloat(g.get("ts"), 0)) >= now_ts - 600]
    if not future_up:
        future_up = upcoming

    up_X_list, up_meta_list = [], []
    for g in future_up:
        feats, meta = fb.extract(g)
        up_X_list.append(feats)
        up_meta_list.append(meta)
    up_X_base = np.array(up_X_list, dtype=np.float64)

    q1_preds = {}
    for t, mdls in q1_models.items():
        X_up = add_threshold_priors(up_X_base, up_meta_list, "q1", t)
        q1_preds[t] = predict_ensemble(mdls, X_up)

    h1_preds = {}
    for t, mdls in h1_models.items():
        X_up = add_threshold_priors(up_X_base, up_meta_list, "h1", t)
        h1_preds[t] = predict_ensemble(mdls, X_up)

    # Write predictions CSV
    out_rows = []
    for i, g in enumerate(future_up):
        ts = int(ffloat(g.get("ts"), 0))
        dt_wat = (
            datetime.datetime.fromtimestamp(ts + 3600, tz=datetime.timezone.utc).strftime("%Y-%m-%d %H:%M")
            if ts > 0 else g.get("date", "")
        )
        m = up_meta_list[i]
        rec = {
            "kickoff_wat": dt_wat,
            "country": g.get("country", ""),
            "league": g.get("league", ""),
            "home": g.get("home", ""),
            "away": g.get("away", ""),
            "exp_home": g.get("exp_home", ""),
            "exp_away": g.get("exp_away", ""),
            "total_line": g.get("total_line", ""),
            "pred_q1_home": round(m["mu_q1_h"], 1),
            "pred_q1_away": round(m["mu_q1_a"], 1),
            "pred_h1_home": round(m["mu_h1_h"], 1),
            "pred_h1_away": round(m["mu_h1_a"], 1),
        }
        for t in Q1_THRESHOLDS:
            if t in q1_preds:
                rec[f"p_q1_both_{t}p"] = round(float(q1_preds[t][i]), 4)
        for t in H1_THRESHOLDS:
            if t in h1_preds:
                rec[f"p_h1_both_{t}p"] = round(float(h1_preds[t][i]), 4)
        out_rows.append(rec)

    fieldnames = list(out_rows[0].keys())
    with open(OUT_PRED_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(out_rows)

    print(f"\nSaved {len(out_rows)} upcoming predictions -> {OUT_PRED_CSV}")

    # Show top upcoming picks for Worldwide Non-USA Pro AND USA
    non_usa = [r for r in out_rows if r["country"].lower() != "usa"]
    usa_only = [r for r in out_rows if r["country"].lower() == "usa" and "ncaa" not in r["league"].lower()]

    if 15 in q1_preds:
        print("\nTOP 12 UPCOMING (WORLDWIDE NON-USA): 1st Quarter Both Teams 15+ Points")
        ranked = sorted(non_usa, key=lambda r: r.get("p_q1_both_15p", 0), reverse=True)[:12]
        for r in ranked:
            print(
                f"  {r['kickoff_wat']} | {r['country'][:12]:12s}: {r['league'][:20]:20s} | "
                f"{r['home'][:18]:18s} vs {r['away'][:18]:18s} | "
                f"Q1 14+: {r.get('p_q1_both_14p',0)*100:4.1f}% | Q1 15+: {r.get('p_q1_both_15p',0)*100:4.1f}% | "
                f"Q1 16+: {r.get('p_q1_both_16p',0)*100:4.1f}%"
            )

    if 32 in h1_preds:
        print("\nTOP 12 UPCOMING (WORLDWIDE NON-USA): 1st Half Both Teams 32+ Points")
        ranked = sorted(non_usa, key=lambda r: r.get("p_h1_both_32p", 0), reverse=True)[:12]
        for r in ranked:
            print(
                f"  {r['kickoff_wat']} | {r['country'][:12]:12s}: {r['league'][:20]:20s} | "
                f"{r['home'][:18]:18s} vs {r['away'][:18]:18s} | "
                f"H1 30+: {r.get('p_h1_both_30p',0)*100:4.1f}% | H1 32+: {r.get('p_h1_both_32p',0)*100:4.1f}% | "
                f"H1 35+: {r.get('p_h1_both_35p',0)*100:4.1f}%"
            )

    if 20 in q1_preds and usa_only:
        print("\nTOP 8 UPCOMING (USA NBA/G-LEAGUE): Q1 20+ & H1 40+ Both Teams")
        ranked = sorted(usa_only, key=lambda r: r.get("p_q1_both_20p", 0), reverse=True)[:8]
        for r in ranked:
            print(
                f"  {r['kickoff_wat']} | {r['league'][:16]:16s} | "
                f"{r['home'][:18]:18s} vs {r['away'][:18]:18s} | "
                f"Q1 20+: {r.get('p_q1_both_20p',0)*100:4.1f}% | H1 40+: {r.get('p_h1_both_40p',0)*100:4.1f}%"
            )


if __name__ == "__main__":
    main()
