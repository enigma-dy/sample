"""
Australia NBL Basketball ML Pipeline (2022-2026) — 100% Free Official ESPN Public API.
Pulls 5 seasons of Australia NBL games, trains 3-model ML Ensemble strictly chronologically,
evaluates OOS accuracy, and predicts this week's upcoming NBL games!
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
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DIR = os.path.dirname(os.path.abspath(__file__))
NBL_JSON = os.path.join(DIR, "nbl_games.json")
NBL_CSV = os.path.join(DIR, "nbl_games.csv")
HEADERS = {"User-Agent": "Mozilla/5.0"}


def fj(url):
    return json.loads(urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS), timeout=15).read().decode())


def fetch_team_season(args):
    tid, yr = args
    url = f"https://site.api.espn.com/apis/site/v2/sports/basketball/nbl/teams/{tid}/schedule?season={yr}"
    try:
        d = fj(url)
        out = []
        for ev in d.get("events") or []:
            eid = ev.get("id")
            dt = (ev.get("date") or "")[:10]
            comp = (ev.get("competitions") or [{}])[0]
            comps = comp.get("competitors") or []
            if len(comps) < 2:
                continue
            hm = next((c for c in comps if c.get("homeAway") == "home"), None)
            aw = next((c for c in comps if c.get("homeAway") == "away"), None)
            if not hm or not aw:
                continue
            status = (comp.get("status") or {}).get("type", {})
            completed = bool(status.get("completed"))
            hs = int(hm.get("score", {}).get("value", 0)) if isinstance(hm.get("score"), dict) else int(hm.get("score") or 0)
            as_ = int(aw.get("score", {}).get("value", 0)) if isinstance(aw.get("score"), dict) else int(aw.get("score") or 0)
            out.append({
                "id": str(eid),
                "season": yr,
                "date": dt,
                "played": completed and (hs + as_) > 80,
                "home_id": str(hm["team"]["id"]),
                "away_id": str(aw["team"]["id"]),
                "home": hm["team"]["displayName"],
                "away": aw["team"]["displayName"],
                "hs": hs,
                "as": as_,
            })
        return out
    except Exception:
        return []


def load_nbl():
    if os.path.exists(NBL_JSON):
        return json.load(open(NBL_JSON, encoding="utf-8"))
    d = fj("https://site.api.espn.com/apis/site/v2/sports/basketball/nbl/teams")
    tids = [str(t["team"]["id"]) for t in d["sports"][0]["leagues"][0]["teams"]]
    tasks = [(tid, yr) for yr in (2022, 2023, 2024, 2025, 2026, 2027) for tid in tids]
    with ThreadPoolExecutor(max_workers=16) as ex:
        chunks = list(ex.map(fetch_team_season, tasks))
    by_id = {}
    for ch in chunks:
        for g in ch:
            by_id[g["id"]] = g
    games = sorted(by_id.values(), key=lambda x: (x["date"], x["id"]))
    json.dump(games, open(NBL_JSON, "w", encoding="utf-8"))
    played = [g for g in games if g["played"]]
    with open(NBL_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["id", "season", "date", "home", "away", "hs", "as"])
        w.writeheader()
        for g in played:
            w.writerow({k: g[k] for k in ["id", "season", "date", "home", "away", "hs", "as"]})
    return games


def build_features(played):
    elo = defaultdict(lambda: 1500.0)
    pf_h = defaultdict(float); pa_h = defaultdict(float); n_h = defaultdict(float)
    pf_a = defaultdict(float); pa_a = defaultdict(float); n_a = defaultdict(float)
    pf_s = defaultdict(float); pa_s = defaultdict(float); n_s = defaultdict(float)
    win_s = defaultdict(float); win_n = defaultdict(float)
    last_dt = {}
    gp = defaultdict(int)

    AVG_H, AVG_A = 91.5, 87.5  # Australia NBL is faster/higher-scoring than EuroLeague!
    PRIOR_K, DEC_S, DEC_L = 6.0, 0.85, 0.95

    def make_x(h, a, d_obj):
        elo_diff = (elo[h] + 45.0) - elo[a]
        p_elo = 1.0 / (1.0 + 10.0 ** (-elo_diff / 400.0))
        h_att = (pf_h[h] + PRIOR_K * AVG_H) / (n_h[h] + PRIOR_K)
        a_def = (pa_a[a] + PRIOR_K * AVG_H) / (n_a[a] + PRIOR_K)
        a_att = (pf_a[a] + PRIOR_K * AVG_A) / (n_a[a] + PRIOR_K)
        h_def = (pa_h[h] + PRIOR_K * AVG_A) / (n_h[h] + PRIOR_K)
        exp_h = 0.5 * (h_att + a_def)
        exp_a = 0.5 * (a_att + h_def)
        h_off_s = (pf_s[h] + 4.0 * 89.5) / (n_s[h] + 4.0)
        h_def_s = (pa_s[h] + 4.0 * 89.5) / (n_s[h] + 4.0)
        a_off_s = (pf_s[a] + 4.0 * 89.5) / (n_s[a] + 4.0)
        a_def_s = (pa_s[a] + 4.0 * 89.5) / (n_s[a] + 4.0)
        h_wr = (win_s[h] + 3.0 * 0.5) / (win_n[h] + 3.0)
        a_wr = (win_s[a] + 3.0 * 0.5) / (win_n[a] + 3.0)
        h_rest = min(14, (d_obj - last_dt[h]).days) if h in last_dt else 7
        a_rest = min(14, (d_obj - last_dt[a]).days) if a in last_dt else 7
        return [
            elo[h], elo[a], elo_diff, p_elo,
            exp_h, exp_a, exp_h + exp_a, exp_h - exp_a, abs(exp_h - exp_a),
            h_off_s, h_def_s, a_off_s, a_def_s,
            h_wr, a_wr, float(h_rest), float(a_rest),
        ]

    X_rows, meta = [], []
    for g in played:
        h, a = g["home_id"], g["away_id"]
        d_obj = datetime.strptime(g["date"], "%Y-%m-%d").date()
        if gp[h] >= 5 and gp[a] >= 5:
            X_rows.append(make_x(h, a, d_obj))
            meta.append(g)

        hs, as_ = g["hs"], g["as"]
        hw = 1.0 if hs > as_ else 0.0
        elo_diff = (elo[h] + 45.0) - elo[a]
        p_exp = 1.0 / (1.0 + 10.0 ** (-elo_diff / 400.0))
        mov = math.log(abs(hs - as_) + 1.0) * (2.2 / ((abs(elo_diff) * 0.001) + 2.2))
        delta = 22.0 * mov * (hw - p_exp)
        elo[h] += delta; elo[a] -= delta
        pf_h[h] = pf_h[h]*DEC_L + hs; pa_h[h] = pa_h[h]*DEC_L + as_; n_h[h] = n_h[h]*DEC_L + 1.0
        pf_a[a] = pf_a[a]*DEC_L + as_; pa_a[a] = pa_a[a]*DEC_L + hs; n_a[a] = n_a[a]*DEC_L + 1.0
        for tm, pf, pa, w in ((h, hs, as_, hw), (a, as_, hs, 1.0 - hw)):
            pf_s[tm] = pf_s[tm]*DEC_S + pf; pa_s[tm] = pa_s[tm]*DEC_S + pa; n_s[tm] = n_s[tm]*DEC_S + 1.0
            win_s[tm] = win_s[tm]*DEC_S + w; win_n[tm] = win_n[tm]*DEC_S + 1.0
            last_dt[tm] = d_obj
            gp[tm] += 1

    return np.array(X_rows, dtype=np.float64), meta, make_x


def main():
    games = load_nbl()
    played = [g for g in games if g["played"]]
    upcoming = [g for g in games if not g["played"] and "2026-11-30" <= g["date"] <= "2026-12-08"]
    print(f"Loaded {len(played)} completed Australia NBL games + {len(upcoming)} upcoming this week.")

    X, meta, make_x = build_features(played)
    # Chronological 70% Train / 30% OOS Test
    split = int(len(meta) * 0.70)
    X_tr, X_te = X[:split], X[split:]
    print(f"Split: Train = {split} games (through {meta[split-1]['date']}) | Strict OOS Test = {len(meta)-split} games ({meta[split]['date']} to {meta[-1]['date']})")

    targets = [
        ("NBL Home Winner",        np.array([1 if g["hs"] > g["as"] else 0 for g in meta])),
        ("NBL Over 165.5 Pts",     np.array([1 if (g["hs"] + g["as"]) >= 166 else 0 for g in meta])),
        ("NBL Over 170.5 Pts",     np.array([1 if (g["hs"] + g["as"]) >= 171 else 0 for g in meta])),
        ("NBL Over 175.5 Pts",     np.array([1 if (g["hs"] + g["as"]) >= 176 else 0 for g in meta])),
        ("NBL Home Over 84.5 Pts", np.array([1 if g["hs"] >= 85 else 0 for g in meta])),
        ("NBL Home +4.5 Safe",     np.array([1 if (g["hs"] - g["as"]) >= -4 else 0 for g in meta])),
    ]

    trained = {}
    print(f"\n{'NBL Market':<24} | {'AUC':>6} | {'Base':>6} | {'Top 50%':>8} | {'Top 25%':>8} | {'Top 10%':>8}")
    print("-" * 74)
    for name, y in targets:
        y_tr, y_te = y[:split], y[split:]
        mdls = [
            make_pipeline(StandardScaler(), LogisticRegression(C=0.25, max_iter=1000)),
            HistGradientBoostingClassifier(max_depth=3, learning_rate=0.03, max_iter=80, min_samples_leaf=20, l2_regularization=2.0, random_state=42),
            RandomForestClassifier(n_estimators=200, max_depth=4, min_samples_leaf=15, random_state=42, n_jobs=-1),
        ]
        ps = []
        for m in mdls:
            m.fit(X_tr, y_tr)
            ps.append(m.predict_proba(X_te)[:, 1])
        ens = sum(ps) / 3.0
        trained[name] = mdls
        auc = roc_auc_score(y_te, ens)
        order = np.argsort(-ens)
        base = 100 * y_te.mean()
        t50 = 100 * y_te[order[:max(5, int(len(y_te)*0.50))]].mean()
        t25 = 100 * y_te[order[:max(5, int(len(y_te)*0.25))]].mean()
        t10 = 100 * y_te[order[:max(5, int(len(y_te)*0.10))]].mean()
        print(f"{name:<24} | {auc:6.4f} | {base:5.1f}% | {t50:7.1f}% | {t25:7.1f}% | {t10:7.1f}%")

    if upcoming:
        print(f"\n=== THIS WEEK'S AUSTRALIA NBL ML PREDICTIONS (N={len(upcoming)}) ===")
        for g in upcoming:
            d_obj = datetime.strptime(g["date"], "%Y-%m-%d").date()
            x = np.array([make_x(g["home_id"], g["away_id"], d_obj)], dtype=np.float64)
            ph = sum(m.predict_proba(x)[0, 1] for m in trained["NBL Home Winner"]) / 3.0
            po165 = sum(m.predict_proba(x)[0, 1] for m in trained["NBL Over 165.5 Pts"]) / 3.0
            po175 = sum(m.predict_proba(x)[0, 1] for m in trained["NBL Over 175.5 Pts"]) / 3.0
            pho84 = sum(m.predict_proba(x)[0, 1] for m in trained["NBL Home Over 84.5 Pts"]) / 3.0
            fav = g["home"] if ph >= 0.5 else g["away"]
            fp = ph if ph >= 0.5 else (1.0 - ph)
            print(f"  {g['date']} | {g['home']} vs {g['away']} | Winner: {fav} ({100*fp:.1f}%) | O165.5: {100*po165:.1f}% | O175.5: {100*po175:.1f}% | Home O84.5: {100*pho84:.1f}%")

if __name__ == "__main__":
    main()
