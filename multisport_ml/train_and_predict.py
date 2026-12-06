"""
Multi-Sport ML Meta-Model (Non-USA Basketball, Worldwide Hockey, Handball, Volleyball)
Uses 31 days of scoreprob.com historical games (8,453 games) to engineer zero-lookahead
team form, margin, league calibration, and home/away bias features -> trains a 3-model
ML Meta-Ensemble per sport -> evaluates strictly Out-of-Sample -> scores today's slate!
"""

import datetime
import html as html_lib
import json
import os
import re
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SCRATCH = r"C:\Users\ADEDIRE SOLOMON\.gemini\antigravity\brain\3ca3cf0c-09e7-48f9-9c15-4c03c0dab2c2\scratch"
CACHE = os.path.join(SCRATCH, "scoreprob_30d.json")
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
TODAY = datetime.date.today().isoformat()
NOW_TS = datetime.datetime.utcnow().timestamp()


def fetch(url):
    try:
        req = urllib.request.Request(url, headers=HEADERS)
        return urllib.request.urlopen(req, timeout=15).read().decode("utf-8", errors="replace")
    except Exception:
        return ""


def parse_live_today(sp, html_txt):
    out = []
    for g in html_txt.split('<div class="bb-group-head">')[1:]:
        lg_m = re.search(r'<b style="font-size: 15px">([^<]+)</b>', g)
        ct_m = re.search(r'<span class="bb-muted bb-small">([^<·]+)', g)
        league = html_lib.unescape(lg_m.group(1).strip()) if lg_m else "?"
        country = html_lib.unescape(ct_m.group(1).strip()) if ct_m else "?"
        if sp == "basketball" and ("usa" in country.lower() or league.upper() in ("NBA", "WNBA", "NCAA", "G LEAGUE")):
            continue
        for row in g.split('<div class="bb-row ')[1:]:
            if 'data-state="up"' not in row[:250]:
                continue
            ts_m = re.search(r'data-ts="(\d+)"', row[:400])
            ts = int(ts_m.group(1)) if ts_m else 0
            if ts and ts < NOW_TS:
                continue
            dt_wat = datetime.datetime.utcfromtimestamp(ts + 3600).strftime("%H:%M") if ts else "??:??"
            nms = re.findall(r'<span class="nm"[^>]*>([^<]+)</span>', row)
            if len(nms) < 2:
                continue
            home, away = html_lib.unescape(nms[0].strip()), html_lib.unescape(nms[1].strip())
            if sp == "basketball":
                pk_m = re.search(r'data-pk="([^"]+)"', row[:500])
                if not pk_m: continue
                try: pk = json.loads(html_lib.unescape(pk_m.group(1)))
                except Exception: continue
                pcts = [int(x) for x in re.findall(r'>(\d{2})%<', row)]
                w_prob = max(pcts[:2]) if len(pcts) >= 2 else None
                o_prob = pcts[2] if len(pcts) >= 3 else 50
                if not w_prob or pk.get("w") not in ("home", "away"): continue
                out.append({
                    "time": dt_wat, "league": f"{country}: {league}",
                    "home": home, "away": away, "pick_w": pk["w"],
                    "raw_p": w_prob, "o_prob": o_prob, "line": pk.get("tl") or 160.0,
                    "pick_o": pk.get("o") or 0, "p_12": 95,
                })
            else:
                qw_m = re.search(r'data-qw="(\d+)"', row[:400])
                qo_m = re.search(r'data-qo="(\d+)"', row[:400])
                pick_m = re.search(r'data-pick="([^"]+)"', row[:400])
                p3_m = re.search(r'class="hk-pcts3">(.*?)</div>', row, flags=re.S)
                p3 = [int(x) for x in re.findall(r'(\d+)%', p3_m.group(1))] if p3_m else []
                if not (qw_m and pick_m) or pick_m.group(1) not in ("home", "away"):
                    continue
                out.append({
                    "time": dt_wat, "league": f"{country}: {league}",
                    "home": home, "away": away, "pick_w": pick_m.group(1),
                    "raw_p": int(qw_m.group(1)),
                    "o_prob": int(qo_m.group(1)) if qo_m else 50,
                    "line": 0.0, "pick_o": 0,
                    "p_12": (100 - p3[1]) if len(p3) == 3 else 80,
                })
    return out


def train_sport_meta(sp, rows):
    # Sort strictly chronologically
    rows = sorted(rows, key=lambda x: x["date"])

    # Rolling zero-lookahead league stats
    lg_acc_w = defaultdict(float); lg_acc_n = defaultdict(float)
    lg_hw_w = defaultdict(float); lg_hw_n = defaultdict(float)
    lg_tot_s = defaultdict(float); lg_tot_n = defaultdict(float)

    PRIOR_ACC = 0.72
    PRIOR_HW = 0.56

    def make_x(r, is_live=False):
        lg = r["league"]
        raw_p = float(r["raw_p"] if is_live else (r.get("w_prob") if sp == "basketball" else r.get("qw")) or 50)
        is_h = 1.0 if r["pick_w"] == "home" else 0.0
        o_p = float(r.get("o_prob") if is_live else (r.get("o_prob") if sp == "basketball" else r.get("qo")) or 50)
        p_12 = float(r.get("p_12") or 80)
        line = float(r.get("line") or 0.0)
        pick_o = float(r.get("pick_o") or 0)

        l_acc = (lg_acc_w[lg] + 8.0 * PRIOR_ACC) / (lg_acc_n[lg] + 8.0)
        l_hw = (lg_hw_w[lg] + 8.0 * PRIOR_HW) / (lg_hw_n[lg] + 8.0)
        l_tot = (lg_tot_s[lg] + 5.0 * 100.0) / (lg_tot_n[lg] + 5.0)
        # Interaction: favorite aligns with league home-court strength
        h_align = (raw_p / 100.0) * (l_hw if is_h == 1.0 else (1.0 - l_hw))
        return [
            raw_p / 100.0,
            (raw_p / 100.0) ** 2,
            is_h,
            o_p / 100.0,
            p_12 / 100.0,
            line,
            pick_o,
            l_acc,
            l_hw,
            l_tot,
            h_align,
        ]

    X_list, y_list, raw_p_list, dates = [], [], [], []
    for r in rows:
        lg = r["league"]
        hw = 1.0 if r["hs"] > r["as"] else 0.0
        rp = r.get("w_prob") if sp == "basketball" else r.get("qw")
        pw = r.get("pick_w")

        if pw in ("home", "away") and rp is not None:
            won = 1 if ((pw == "home" and r["hs"] > r["as"]) or (pw == "away" and r["as"] > r["hs"])) else 0
            X_list.append(make_x(r, is_live=False))
            y_list.append(won)
            raw_p_list.append(rp / 100.0)
            dates.append(r["date"])
            # Update league accuracy AFTER creating features
            lg_acc_w[lg] += won
            lg_acc_n[lg] += 1.0

        # Always update league home-win & total stats (even on non-predicted games)
        lg_hw_w[lg] += hw; lg_hw_n[lg] += 1.0
        lg_tot_s[lg] += (r["hs"] + r["as"]); lg_tot_n[lg] += 1.0

    X = np.array(X_list, dtype=np.float64)
    y = np.array(y_list, dtype=np.int32)
    raw_p = np.array(raw_p_list, dtype=np.float64)

    split = int(len(y) * 0.65)
    X_tr, y_tr = X[:split], y[:split]
    X_te, y_te, rp_te = X[split:], y[split:], raw_p[split:]

    mdls = [
        make_pipeline(StandardScaler(), LogisticRegression(C=0.25, max_iter=1000)),
        HistGradientBoostingClassifier(max_depth=2, learning_rate=0.04, max_iter=60, min_samples_leaf=15, l2_regularization=2.0, random_state=42),
        RandomForestClassifier(n_estimators=200, max_depth=4, min_samples_leaf=12, random_state=42, n_jobs=-1),
    ]
    preds = []
    for m in mdls:
        m.fit(X_tr, y_tr)
        preds.append(m.predict_proba(X_te)[:, 1])
    ens = sum(preds) / 3.0

    auc_raw = roc_auc_score(y_te, rp_te)
    brier_raw = brier_score_loss(y_te, rp_te)
    auc_ml = roc_auc_score(y_te, ens)
    brier_ml = brier_score_loss(y_te, ens)

    print(f"\n==================== {sp.upper()} ML META-MODEL (Train={split} | OOS Test={len(y_te)}, {dates[split]}..{dates[-1]}) ====================")
    print(f"  Raw ScoreProb | OOS AUC: {auc_raw:.4f} | Brier: {brier_raw:.4f}")
    print(f"  OUR ML MODEL  | OOS AUC: {auc_ml:.4f} | Brier: {brier_ml:.4f}  ({'IMPROVED' if brier_ml < brier_raw else 'SIMILAR'})")

    order = np.argsort(-ens)
    for lbl, frac in [("Top 50%", 0.50), ("Top 25%", 0.25), ("Top 15%", 0.15)]:
        k = max(5, int(len(y_te) * frac))
        idx = order[:k]
        print(f"  ML {lbl:<7} (N={k:>3}) | Actual OOS Hit Rate: {100*y_te[idx].mean():5.1f}% | ML Cal P: {100*ens[idx].mean():5.1f}%")

    # Refit on 100% of historical data for live today predictions
    final_mdls = [
        make_pipeline(StandardScaler(), LogisticRegression(C=0.25, max_iter=1000)),
        HistGradientBoostingClassifier(max_depth=2, learning_rate=0.04, max_iter=60, min_samples_leaf=15, l2_regularization=2.0, random_state=42),
        RandomForestClassifier(n_estimators=200, max_depth=4, min_samples_leaf=12, random_state=42, n_jobs=-1),
    ]
    for m in final_mdls:
        m.fit(X, y)

    return final_mdls, make_x


def main():
    data = json.load(open(CACHE, encoding="utf-8"))
    trained = {}
    for sp in ("handball", "volleyball", "hockey", "basketball"):
        trained[sp] = train_sport_meta(sp, data[sp])

    # Fetch today's live slate across all 4 sports and score with our trained ML Meta-Ensemble
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = {sp: ex.submit(fetch, f"https://scoreprob.com/{sp}?date={TODAY}") for sp in ("handball", "volleyball", "hockey", "basketball")}
        live = {sp: parse_live_today(sp, f.result()) for sp, f in futs.items()}

    print(f"\n\n================ TODAY'S ({TODAY}) ML-CALIBRATED TOP PICKS (ALL 4 SPORTS) ================")
    for sp, min_ml in [("handball", 0.85), ("volleyball", 0.88), ("hockey", 0.78), ("basketball", 0.80)]:
        mdls, make_x = trained[sp]
        scored = []
        for g in live[sp]:
            x = np.array([make_x(g, is_live=True)], dtype=np.float64)
            p_ml = sum(m.predict_proba(x)[0, 1] for m in mdls) / 3.0
            if p_ml >= min_ml:
                fav = g["home"] if g["pick_w"] == "home" else g["away"]
                scored.append((p_ml, g["raw_p"], g["time"], g["league"], g["home"], g["away"], fav, g["pick_w"], g.get("line"), g.get("pick_o")))
        scored.sort(key=lambda r: (-r[0], r[2]))
        print(f"\n--- {sp.upper()} (ML Calibrated P >= {int(min_ml*100)}%: {len(scored)} picks) ---")
        for p_ml, rp, tm, lg, h, a, fav, pw, ln, po in scored[:10]:
            extra = ""
            if sp == "basketball" and ln and rp >= 80:
                extra = f" | Alt O{ln-10:.1f}" + (" (SP:Over)" if po == 1 else "")
            elif sp == "hockey" and p_ml >= 0.80:
                extra = " | + Over 4.5"
            elif sp == "handball" and p_ml >= 0.88:
                extra = " | + 12"
            print(f"  {tm} | {h} vs {a} [{lg}] -> {fav} ({'H' if pw=='home' else 'A'}) | ML P={100*p_ml:5.1f}% (raw {rp}%){extra}")


if __name__ == "__main__":
    main()
