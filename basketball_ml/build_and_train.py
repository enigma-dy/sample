"""
Non-USA Basketball ML Pipeline (EuroLeague + EuroCup, 2019-2026)
Official public EuroLeague API (zero auth, zero proxy) -> CSV dataset ->
24 zero-lookahead features -> 3-model ML Ensemble -> Strict OOS Evaluation -> Upcoming Predictions.
"""

import csv
import json
import math
import os
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(DIR, "euro_basketball.csv")
JSON_PATH = os.path.join(DIR, "euro_basketball.json")

HEADERS = {"User-Agent": "Mozilla/5.0", "Accept": "application/json"}
COMPS = [("E", "EuroLeague"), ("U", "EuroCup")]
YEARS = [2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026]


def fetch_comp_season(args):
    code, cname, yr = args
    url = f"https://api-live.euroleague.net/v2/competitions/{code}/seasons/{code}{yr}/games"
    try:
        req = urllib.request.Request(url, headers=HEADERS)
        with urllib.request.urlopen(req, timeout=15) as r:
            d = json.loads(r.read().decode("utf-8", errors="replace"))
        items = d.get("data") if isinstance(d, dict) else d
        out = []
        for g in items or []:
            loc = g.get("local") or {}
            rd = g.get("road") or {}
            lc = (loc.get("club") or {})
            rc = (rd.get("club") or {})
            dt = (g.get("date") or "")[:10]
            if not dt or not lc.get("code") or not rc.get("code"):
                continue
            played = bool(g.get("played"))
            lp = loc.get("partials") or {}
            rp = rd.get("partials") or {}
            is_ot = 1 if (lp.get("extraPeriods") or rp.get("extraPeriods")) else 0
            h1 = (lp.get("partials1") or 0) + (lp.get("partials2") or 0)
            a1 = (rp.get("partials1") or 0) + (rp.get("partials2") or 0)
            out.append({
                "comp": cname,
                "season": yr,
                "date": dt,
                "played": played,
                "home_code": lc["code"],
                "away_code": rc["code"],
                "home": lc.get("name", lc["code"]),
                "away": rc.get("name", rc["code"]),
                "hs": int(loc.get("score") or 0),
                "as": int(rd.get("score") or 0),
                "h1": int(h1),
                "a1": int(a1),
                "is_ot": is_ot,
            })
        return out
    except Exception:
        return []


def load_or_fetch():
    if os.path.exists(JSON_PATH):
        return json.load(open(JSON_PATH, encoding="utf-8"))
    tasks = [(c, n, y) for c, n in COMPS for y in YEARS]
    with ThreadPoolExecutor(max_workers=12) as ex:
        chunks = list(ex.map(fetch_comp_season, tasks))
    all_games = [g for ch in chunks for g in ch]
    all_games.sort(key=lambda x: (x["date"], x["comp"], x["home_code"]))
    json.dump(all_games, open(JSON_PATH, "w", encoding="utf-8"))

    played_only = [g for g in all_games if g["played"] and (g["hs"] + g["as"]) > 60]
    fields = ["comp", "season", "date", "home_code", "away_code", "home", "away", "hs", "as", "h1", "a1", "is_ot"]
    with open(CSV_PATH, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for g in played_only:
            w.writerow({k: g[k] for k in fields})
    return all_games


def build_features(played_games):
    elo = defaultdict(lambda: 1500.0)
    pf_h = defaultdict(float); pa_h = defaultdict(float); n_h = defaultdict(float)
    pf_a = defaultdict(float); pa_a = defaultdict(float); n_a = defaultdict(float)
    pf_s = defaultdict(float); pa_s = defaultdict(float); n_s = defaultdict(float)
    pf_l = defaultdict(float); pa_l = defaultdict(float); n_l = defaultdict(float)
    h1_pf = defaultdict(float); h1_pa = defaultdict(float); h1_n = defaultdict(float)
    win_s = defaultdict(float); win_n = defaultdict(float)
    last_dt = {}
    gp = defaultdict(int)

    AVG_H, AVG_A = 83.0, 78.5
    PRIOR_K = 6.0
    DEC_S, DEC_L = 0.85, 0.95

    def make_x(comp, h, a, d_obj):
        is_el = 1.0 if comp == "EuroLeague" else 0.0
        h_elo, a_elo = elo[h], elo[a]
        elo_diff = (h_elo + 55.0) - a_elo  # European home court ~55 Elo pts
        p_elo = 1.0 / (1.0 + 10.0 ** (-elo_diff / 400.0))

        h_att = (pf_h[h] + PRIOR_K * AVG_H) / (n_h[h] + PRIOR_K)
        a_def = (pa_a[a] + PRIOR_K * AVG_H) / (n_a[a] + PRIOR_K)
        a_att = (pf_a[a] + PRIOR_K * AVG_A) / (n_a[a] + PRIOR_K)
        h_def = (pa_h[h] + PRIOR_K * AVG_A) / (n_h[h] + PRIOR_K)

        exp_h = 0.5 * (h_att + a_def)
        exp_a = 0.5 * (a_att + h_def)
        exp_tot = exp_h + exp_a
        exp_margin = exp_h - exp_a

        h_off_s = (pf_s[h] + 4.0 * 80.5) / (n_s[h] + 4.0)
        h_def_s = (pa_s[h] + 4.0 * 80.5) / (n_s[h] + 4.0)
        a_off_s = (pf_s[a] + 4.0 * 80.5) / (n_s[a] + 4.0)
        a_def_s = (pa_s[a] + 4.0 * 80.5) / (n_s[a] + 4.0)

        h_net_l = (pf_l[h] - pa_l[h]) / (n_l[h] + 6.0)
        a_net_l = (pf_l[a] - pa_l[a]) / (n_l[a] + 6.0)

        h1_exp = 0.5 * ((h1_pf[h] + 5.0 * 40.5) / (h1_n[h] + 5.0) + (h1_pa[a] + 5.0 * 40.5) / (h1_n[a] + 5.0))
        a1_exp = 0.5 * ((h1_pf[a] + 5.0 * 39.0) / (h1_n[a] + 5.0) + (h1_pa[h] + 5.0 * 39.0) / (h1_n[h] + 5.0))

        h_wr = (win_s[h] + 3.0 * 0.5) / (win_n[h] + 3.0)
        a_wr = (win_s[a] + 3.0 * 0.5) / (win_n[a] + 3.0)

        h_rest = min(14, (d_obj - last_dt[h]).days) if h in last_dt else 7
        a_rest = min(14, (d_obj - last_dt[a]).days) if a in last_dt else 7

        return [
            is_el, h_elo, a_elo, elo_diff, p_elo,
            exp_h, exp_a, exp_tot, exp_margin, abs(exp_margin),
            h_off_s, h_def_s, a_off_s, a_def_s,
            h_net_l, a_net_l, h_net_l - a_net_l,
            h1_exp, a1_exp, h1_exp + a1_exp,
            h_wr, a_wr, float(h_rest), float(a_rest),
        ]

    X_rows, meta = [], []
    for g in played_games:
        h, a = g["home_code"], g["away_code"]
        d_obj = datetime.strptime(g["date"], "%Y-%m-%d").date()
        if gp[h] >= 5 and gp[a] >= 5:
            X_rows.append(make_x(g["comp"], h, a, d_obj))
            meta.append(g)

        # Update states AFTER game
        hs, as_ = g["hs"], g["as"]
        hw = 1.0 if hs > as_ else 0.0
        # Elo update with margin multiplier
        elo_diff = (elo[h] + 55.0) - elo[a]
        p_exp = 1.0 / (1.0 + 10.0 ** (-elo_diff / 400.0))
        mov_mult = math.log(abs(hs - as_) + 1.0) * (2.2 / ((abs(elo_diff) * 0.001) + 2.2))
        delta = 22.0 * mov_mult * (hw - p_exp)
        elo[h] += delta
        elo[a] -= delta

        pf_h[h] = pf_h[h]*DEC_L + hs; pa_h[h] = pa_h[h]*DEC_L + as_; n_h[h] = n_h[h]*DEC_L + 1.0
        pf_a[a] = pf_a[a]*DEC_L + as_; pa_a[a] = pa_a[a]*DEC_L + hs; n_a[a] = n_a[a]*DEC_L + 1.0
        for tm, pf, pa, w, p1f, p1a in ((h, hs, as_, hw, g["h1"], g["a1"]), (a, as_, hs, 1.0 - hw, g["a1"], g["h1"])):
            pf_s[tm] = pf_s[tm]*DEC_S + pf; pa_s[tm] = pa_s[tm]*DEC_S + pa; n_s[tm] = n_s[tm]*DEC_S + 1.0
            pf_l[tm] = pf_l[tm]*DEC_L + pf; pa_l[tm] = pa_l[tm]*DEC_L + pa; n_l[tm] = n_l[tm]*DEC_L + 1.0
            h1_pf[tm] = h1_pf[tm]*DEC_L + p1f; h1_pa[tm] = h1_pa[tm]*DEC_L + p1a; h1_n[tm] = h1_n[tm]*DEC_L + 1.0
            win_s[tm] = win_s[tm]*DEC_S + w; win_n[tm] = win_n[tm]*DEC_S + 1.0
            last_dt[tm] = d_obj
            gp[tm] += 1

    return np.array(X_rows, dtype=np.float64), meta, make_x


def eval_target(X_tr, y_tr, X_te, y_te, title):
    models = {
        "LogReg": make_pipeline(StandardScaler(), LogisticRegression(C=0.25, max_iter=1000)),
        "HistGBM": HistGradientBoostingClassifier(max_depth=3, learning_rate=0.03, max_iter=100, min_samples_leaf=30, l2_regularization=2.0, random_state=42),
        "RandForest": RandomForestClassifier(n_estimators=200, max_depth=5, min_samples_leaf=25, random_state=42, n_jobs=-1),
    }
    preds = []
    for m in models.values():
        m.fit(X_tr, y_tr)
        preds.append(m.predict_proba(X_te)[:, 1])
    ens = sum(preds) / len(preds)
    auc = roc_auc_score(y_te, ens)
    brier = brier_score_loss(y_te, ens)
    print(f"\n=== {title} | OOS ROC-AUC: {auc:.4f} | Brier: {brier:.4f} | Base: {100*y_te.mean():.1f}% (N={len(y_te)}) ===")

    order = np.argsort(-ens)
    for lbl, frac in [("Top 50%", 0.50), ("Top 25%", 0.25), ("Top 15%", 0.15), ("Top 10%", 0.10), ("Top 5%", 0.05)]:
        k = max(5, int(len(y_te) * frac))
        idx = order[:k]
        print(f"  {lbl:<8} (N={k:>3}) | Actual OOS Hit Rate: {100*y_te[idx].mean():5.1f}% | Avg Pred P: {100*ens[idx].mean():5.1f}%")
    return models, ens


def main():
    all_games = load_or_fetch()
    played = [g for g in all_games if g["played"] and (g["hs"] + g["as"]) > 60]
    upcoming = [g for g in all_games if not g["played"] and g["date"] >= "2026-11-30" and g["date"] <= "2026-12-07"]
    print(f"Loaded {len(played)} completed EuroLeague/EuroCup games (2019-2026) + {len(upcoming)} upcoming this week.")

    X, meta, make_x = build_features(played)
    tr = np.array([g["season"] <= 2024 for g in meta])
    te = ~tr
    print(f"Split: Train (2019-2024) = {tr.sum()} games | Strict OOS Test (2025-2026) = {te.sum()} games")

    y_hw = np.array([1 if g["hs"] > g["as"] else 0 for g in meta])
    y_no_ot = np.array([1 if g["is_ot"] == 0 else 0 for g in meta])
    y_o155 = np.array([1 if (g["hs"] + g["as"]) >= 156 else 0 for g in meta])
    y_u175 = np.array([1 if (g["hs"] + g["as"]) <= 175 else 0 for g in meta])
    y_1h_o75 = np.array([1 if (g["h1"] + g["a1"]) >= 76 else 0 for g in meta])

    m_hw, p_hw = eval_target(X[tr], y_hw[tr], X[te], y_hw[te], "HOME WINNER (INCL. OT)")

    # Symmetric Strong Favorite (pick Home if p_hw >= 0.5 else Away!)
    pick_home = p_hw >= 0.5
    conf = np.where(pick_home, p_hw, 1.0 - p_hw)
    won_fav = np.where(pick_home, y_hw[te] == 1, y_hw[te] == 0).astype(float)
    print(f"\n=== ML PICK WINNER (HOME OR AWAY — HIGHEST CONFIDENCE SIDE) | OOS N={len(won_fav)} ===")
    order_f = np.argsort(-conf)
    for lbl, frac in [("All (100%)", 1.0), ("Top 50%", 0.50), ("Top 25%", 0.25), ("Top 15%", 0.15), ("Top 10%", 0.10)]:
        k = max(5, int(len(won_fav) * frac))
        idx = order_f[:k]
        print(f"  {lbl:<10} (N={k:>3}) | Actual OOS Hit Rate: {100*won_fav[idx].mean():5.1f}% | Avg Conf: {100*conf[idx].mean():5.1f}%")

    print(f"\n=== NO OVERTIME (REGULATION WIN) | OOS Base: {100*y_no_ot[te].mean():.1f}% ({y_no_ot[te].sum()}/{len(y_no_ot[te])}) ===")
    m_o155, _ = eval_target(X[tr], y_o155[tr], X[te], y_o155[te], "OVER 155.5 TOTAL POINTS")
    m_u175, _ = eval_target(X[tr], y_u175[tr], X[te], y_u175[te], "UNDER 175.5 TOTAL POINTS")
    m_1h, _   = eval_target(X[tr], y_1h_o75[tr], X[te], y_1h_o75[te], "1ST HALF OVER 75.5 POINTS")

    # Predict upcoming EuroLeague & EuroCup games this week
    if upcoming:
        print(f"\n=== UPCOMING EUROLEAGUE & EUROCUP ML PREDICTIONS (Nov 30 - Dec 7, N={len(upcoming)}) ===")
        rows = []
        for g in upcoming:
            d_obj = datetime.strptime(g["date"], "%Y-%m-%d").date()
            x = np.array([make_x(g["comp"], g["home_code"], g["away_code"], d_obj)], dtype=np.float64)
            ph = sum(m.predict_proba(x)[0, 1] for m in m_hw.values()) / 3.0
            po = sum(m.predict_proba(x)[0, 1] for m in m_o155.values()) / 3.0
            pu = sum(m.predict_proba(x)[0, 1] for m in m_u175.values()) / 3.0
            fav_side = g["home"] if ph >= 0.5 else g["away"]
            fav_p = ph if ph >= 0.5 else (1.0 - ph)
            rows.append((fav_p, g["date"], g["comp"], g["home"], g["away"], fav_side, po, pu))
        rows.sort(key=lambda r: -r[0])
        for fp, dt, comp, h, a, fside, po, pu in rows[:15]:
            print(f"  {dt} | {comp:<10} | {h} vs {a} | ML Pick: {fside} ({100*fp:.1f}%) | O155.5: {100*po:.1f}% | U175.5: {100*pu:.1f}%")


if __name__ == "__main__":
    main()
