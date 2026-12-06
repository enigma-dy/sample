"""
Walk-forward Train & Test pipeline for First 10 Minutes Corners Under(1.5).

1. Syncs historical ESPN completed matches with exact 1'-10' corner timelines (cached in SQLite).
2. Fetches historical RatingBet Under 9.5 Corners % for the same dates (cached in SQLite).
3. Builds strictly leak-free pre-match features (rolling prior team 0-10' corner rates,
   rolling prior FT corner rates, RatingBet Under 9.5 %, league baseline).
4. Splits chronologically into Train (first 65% of matches) and Out-of-Sample Test (last 35%).
5. Fits an L2-regularized Logistic Regression + Negative Binomial dispersion parameter,
   evaluates singles + 2-fold/3-fold accas strictly out-of-sample, and saves weights to model_weights.json.
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

import sources

WEIGHTS_PATH = Path(__file__).resolve().parent / "model_weights.json"


def init_rb_cache(conn):
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS rb_history (
            match_date TEXT,
            league TEXT,
            home TEXT,
            away TEXT,
            over_pct INTEGER,
            under_pct INTEGER,
            PRIMARY KEY (match_date, home, away)
        );
        CREATE TABLE IF NOT EXISTS rb_days_fetched (
            day TEXT PRIMARY KEY,
            fetched_at TEXT
        );
        """
    )
    conn.commit()


def sync_ratingbet_history(days_back: int = 38) -> int:
    conn = sources.init_db()
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS rb85_history (
            match_date TEXT, home TEXT, away TEXT, over_pct INTEGER, under_pct INTEGER,
            PRIMARY KEY (match_date, home, away)
        );
        CREATE TABLE IF NOT EXISTS rb85_days_fetched (day TEXT PRIMARY KEY);
        """
    )
    today = datetime.date.today()
    days_to_fetch = []
    for d in range(1, days_back + 1):
        dt = (today - datetime.timedelta(days=d)).isoformat()
        if not conn.execute("SELECT 1 FROM rb85_days_fetched WHERE day = ?", (dt,)).fetchone():
            days_to_fetch.append(dt)

    added = 0
    if days_to_fetch:
        rows = sources.fetch_ratingbet(days_to_fetch, line="8-5")
        for r in rows:
            conn.execute(
                """
                INSERT OR IGNORE INTO rb85_history (match_date, home, away, over_pct, under_pct)
                VALUES (?, ?, ?, ?, ?)
                """,
                (r["date"], r["home"], r["away"], r["over_pct"], r["under_pct"]),
            )
            added += 1
        for dt in days_to_fetch:
            conn.execute("INSERT OR REPLACE INTO rb85_days_fetched (day) VALUES (?)", (dt,))
        conn.commit()
    conn.close()
    return added


def build_dataset(days_back: int = 25) -> list[dict]:
    conn = sources.init_db()
    init_rb_cache(conn)
    cutoff = (datetime.date.today() - datetime.timedelta(days=days_back + 1)).isoformat()

    espn_rows = [
        dict(r)
        for r in conn.execute(
            "SELECT * FROM espn_matches WHERE match_date >= ? ORDER BY match_date ASC, event_id ASC",
            (cutoff,),
        ).fetchall()
    ]
    rb_rows = [
        dict(r)
        for r in conn.execute(
            "SELECT * FROM rb85_history WHERE match_date >= ?",
            (cutoff,),
        ).fetchall()
    ]
    conn.close()

    # Index RatingBet by date (and +/- 1 day for UTC timezone shifts)
    rb_by_date: dict[str, list[dict]] = defaultdict(list)
    for r in rb_rows:
        rb_by_date[r["match_date"]].append(r)

    # Rolling strictly-prior team stats (no lookahead leakage!)
    team_c10: dict[str, list[int]] = defaultdict(list)
    team_ft: dict[str, list[int]] = defaultdict(list)
    prior_c10 = 0.85
    prior_ft = 9.5

    dataset = []
    for m in espn_rows:
        dt = m["match_date"]
        d_obj = datetime.date.fromisoformat(dt)
        cand_rb = (
            rb_by_date.get(dt, [])
            + rb_by_date.get((d_obj - datetime.timedelta(days=1)).isoformat(), [])
            + rb_by_date.get((d_obj + datetime.timedelta(days=1)).isoformat(), [])
        )
        rb = sources.match_fixture(m["home"], m["away"], cand_rb)

        hn, an = m["home_norm"], m["away_norm"]
        h_hist_c10 = team_c10[hn]
        a_hist_c10 = team_c10[an]
        h_hist_ft = team_ft[hn]
        a_hist_ft = team_ft[an]

        # Bayesian shrinkage for prior team 0-10' corner rate and FT corners
        prior_w = 5.0
        h_c10_est = (sum(h_hist_c10) + prior_w * prior_c10) / (len(h_hist_c10) + prior_w)
        a_c10_est = (sum(a_hist_c10) + prior_w * prior_c10) / (len(a_hist_c10) + prior_w)
        h_ft_est = (sum(h_hist_ft) + prior_w * prior_ft) / (len(h_hist_ft) + prior_w)
        a_ft_est = (sum(a_hist_ft) + prior_w * prior_ft) / (len(a_hist_ft) + prior_w)

        h_burst = sum(1 for x in h_hist_c10 if x >= 2) / len(h_hist_c10) if h_hist_c10 else 0.22
        a_burst = sum(1 for x in a_hist_c10 if x >= 2) / len(a_hist_c10) if a_hist_c10 else 0.22

        dataset.append({
            "event_id": m["event_id"],
            "match_date": dt,
            "home": m["home"],
            "away": m["away"],
            "c10_total": m["c10_total"],
            "total_corners": m["total_corners"],
            "y_u15": 1 if m["c10_total"] <= 1 else 0,
            "y_u05": 1 if m["c10_total"] == 0 else 0,
            "has_rb": 1 if rb is not None else 0,
            "rb_under_pct": rb["under_pct"] if rb is not None else 35,
            "avg_team_c10": (h_c10_est + a_c10_est) / 2.0,
            "avg_team_ft": (h_ft_est + a_ft_est) / 2.0,
            "avg_burst": (h_burst + a_burst) / 2.0,
            "hist_n": len(h_hist_c10) + len(a_hist_c10),
        })

        # Update rolling history AFTER recording features
        team_c10[hn].append(m["c10_total"])
        team_c10[an].append(m["c10_total"])
        if m["total_corners"] is not None:
            team_ft[hn].append(m["total_corners"])
            team_ft[an].append(m["total_corners"])

    return dataset


def featurize(rows: list[dict]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    X = np.array(
        [
            [
                1.0,
                (r["rb_under_pct"] - 40.0) / 15.0,
                float(r["has_rb"]),
                (r["avg_team_c10"] - 0.85) / 0.35,
                (r["avg_team_ft"] - 9.5) / 2.0,
                (r["avg_burst"] - 0.22) / 0.15,
            ]
            for r in rows
        ],
        dtype=float,
    )
    y15 = np.array([r["y_u15"] for r in rows], dtype=float)
    y05 = np.array([r["y_u05"] for r in rows], dtype=float)
    return X, y15, y05


def fit_logistic(X: np.ndarray, y: np.ndarray, l2: float = 2.0) -> np.ndarray:
    def loss_and_grad(w):
        z = np.clip(X @ w, -20.0, 20.0)
        p = 1.0 / (1.0 + np.exp(-z))
        eps = 1e-9
        nll = -np.mean(y * np.log(p + eps) + (1.0 - y) * np.log(1.0 - p + eps))
        reg = 0.5 * l2 * np.sum(w[1:] ** 2) / len(y)
        grad = (X.T @ (p - y)) / len(y)
        grad[1:] += (l2 / len(y)) * w[1:]
        return nll + reg, grad

    res = minimize(loss_and_grad, np.zeros(X.shape[1]), jac=True, method="BFGS")
    return res.x


def predict_proba(X: np.ndarray, w: np.ndarray) -> np.ndarray:
    z = np.clip(X @ w, -20.0, 20.0)
    return 1.0 / (1.0 + np.exp(-z))


def fit_nb_dispersion(c10_values: list[int]) -> float:
    """Fits Negative Binomial dispersion k by method of moments on observed 0-10' corner counts."""
    arr = np.array(c10_values, dtype=float)
    mu = float(np.mean(arr))
    var = float(np.var(arr, ddof=1))
    if var <= mu + 1e-6:
        return 10.0  # Near-Poisson
    return max(0.8, min(10.0, (mu * mu) / (var - mu)))


def evaluate_accas_by_day(test_rows: list[dict], probs: np.ndarray, prob_thresh: float, k_legs: int, avg_leg_odds: float = 1.28):
    by_day: dict[str, list[tuple[float, int]]] = defaultdict(list)
    for r, p in zip(test_rows, probs):
        if p >= prob_thresh:
            by_day[r["match_date"]].append((float(p), r["y_u15"]))

    won_accas = lost_accas = 0
    for dt, items in sorted(by_day.items()):
        items.sort(key=lambda x: -x[0])
        if len(items) < k_legs:
            continue
        legs = items[:k_legs]
        if all(y == 1 for _, y in legs):
            won_accas += 1
        else:
            lost_accas += 1

    tot = won_accas + lost_accas
    if tot == 0:
        return None
    acca_odds = avg_leg_odds ** k_legs
    pnl = won_accas * (acca_odds - 1.0) - lost_accas
    return {
        "days": tot,
        "won": won_accas,
        "lost": lost_accas,
        "hit_rate": won_accas / tot,
        "acca_odds": acca_odds,
        "pnl": pnl,
        "roi": pnl / tot,
    }


def main():
    parser = argparse.ArgumentParser(description="Train & Test 10-Min Corners Under(1.5) Model")
    parser.add_argument("--days", type=int, default=38, help="Historical days to pull (default: 38)")
    args = parser.parse_args()

    print(f"1. Syncing last {args.days} days of ESPN 0-10' corner timelines...")
    espn_added = sources.sync_espn_history(days_back=args.days)
    print(f"   Added {espn_added} new ESPN matches to SQLite.")

    print(f"2. Syncing last {args.days} days of RatingBet Under 9.5 Corners...")
    rb_added = sync_ratingbet_history(days_back=args.days)
    print(f"   Added {rb_added} new RatingBet entries to SQLite.")

    dataset = build_dataset(days_back=args.days)
    if len(dataset) < 40:
        print(f"Not enough historical matches ({len(dataset)}) to train/test.")
        return

    # Strict chronological split: 65% Train, 35% Out-of-Sample Test
    split_idx = int(len(dataset) * 0.65)
    train_rows = dataset[:split_idx]
    test_rows = dataset[split_idx:]

    X_tr, y15_tr, y05_tr = featurize(train_rows)
    X_te, y15_te, y05_te = featurize(test_rows)

    w15 = fit_logistic(X_tr, y15_tr, l2=3.0)
    w05 = fit_logistic(X_tr, y05_tr, l2=3.0)
    nb_k = fit_nb_dispersion([r["c10_total"] for r in train_rows])

    p15_tr = predict_proba(X_tr, w15)
    p15_te = predict_proba(X_te, w15)
    p05_te = predict_proba(X_te, w05)

    def brier(y, p):
        return float(np.mean((y - p) ** 2))

    print(f"\n=== DATASET SUMMARY ===")
    print(f"  Total matches with exact 1'-10' corner timelines: {len(dataset)}")
    print(f"  Train: {len(train_rows)} matches ({train_rows[0]['match_date']} to {train_rows[-1]['match_date']}) | Base U1.5: {100*y15_tr.mean():.1f}%")
    print(f"  Test:  {len(test_rows)} matches ({test_rows[0]['match_date']} to {test_rows[-1]['match_date']}) | Base U1.5: {100*y15_te.mean():.1f}%")
    print(f"  Empirical 0-10' corners mean={np.mean([r['c10_total'] for r in train_rows]):.3f}, var={np.var([r['c10_total'] for r in train_rows], ddof=1):.3f} -> Fitted NB dispersion k={nb_k:.2f}")

    feat_names = ["bias", "rb_under_pct", "has_rb", "team_c10_hist", "team_ft_hist", "team_burst_hist"]
    print("\n=== LEARNED WEIGHTS (Under 1.5) ===")
    for name, val in zip(feat_names, w15):
        print(f"  {name:16s}: {val:+.4f}")

    base_brier = brier(y15_te, np.full_like(y15_te, y15_tr.mean()))
    mod_brier = brier(y15_te, p15_te)
    print(f"\n=== OUT-OF-SAMPLE TEST CALIBRATION (n={len(test_rows)}) ===")
    print(f"  Baseline Brier: {base_brier:.4f} | Model Brier: {mod_brier:.4f} ({'IMPROVED' if mod_brier < base_brier else 'NO GAIN'})")

    print("\n=== OUT-OF-SAMPLE SINGLES PERFORMANCE BY CONFIDENCE THRESHOLD (assuming 1.28 avg odds) ===")
    for th in [0.0, 0.76, 0.78, 0.80, 0.82]:
        mask = p15_te >= th
        n = int(mask.sum())
        if n == 0:
            continue
        w = int(y15_te[mask].sum())
        l = n - w
        pnl = w * 0.28 - l
        u05_hits = int(y05_te[mask].sum())
        print(
            f"  P(U1.5) >= {100*th:4.1f}% | n={n:3d} | U1.5: {w:3d}W-{l:2d}L ({100*w/n:5.1f}%) | "
            f"Sim ROI @1.28: {100*pnl/n:+5.1f}% | U0.5: {u05_hits}/{n} ({100*u05_hits/n:4.1f}%)"
        )

    # Also check RatingBet Under >= 55% and >= 60% directly on Test set
    print("\n=== OUT-OF-SAMPLE RATINGBET FILTER ON TEST SET ===")
    for rb_th in [50, 55, 60]:
        sub = [r for r in test_rows if r["has_rb"] and r["rb_under_pct"] >= rb_th]
        if not sub:
            continue
        w = sum(r["y_u15"] for r in sub)
        l = len(sub) - w
        u05 = sum(r["y_u05"] for r in sub)
        pnl = w * 0.28 - l
        print(f"  RB Under 9.5 >= {rb_th}% | n={len(sub):3d} | U1.5: {w:2d}W-{l:2d}L ({100*w/len(sub):5.1f}%) | Sim ROI @1.28: {100*pnl/len(sub):+5.1f}% | U0.5: {u05}/{len(sub)} ({100*u05/len(sub):4.1f}%)")

    print("\n=== OUT-OF-SAMPLE DAILY ACCA SIMULATION (Test Set, top K picks/day @ 1.28/leg) ===")
    for th in [0.76, 0.78, 0.80]:
        for k in (2, 3):
            res = evaluate_accas_by_day(test_rows, p15_te, th, k, avg_leg_odds=1.28)
            if res:
                print(
                    f"  {k}-Fold (P>={100*th:.0f}%): {res['won']}W-{res['lost']}L ({100*res['hit_rate']:.1f}%) "
                    f"@ {res['acca_odds']:.2f} odds | PnL: {res['pnl']:+.2f}u (ROI: {100*res['roi']:+.1f}%)"
                )

    payload = {
        "trained_at": datetime.datetime.utcnow().isoformat(timespec="seconds") + "Z",
        "train_n": len(train_rows),
        "test_n": len(test_rows),
        "nb_k": round(nb_k, 3),
        "feature_names": feat_names,
        "w15": [round(float(x), 6) for x in w15],
        "w05": [round(float(x), 6) for x in w05],
        "test_brier": round(mod_brier, 5),
        "baseline_brier": round(base_brier, 5),
    }
    WEIGHTS_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved trained model weights to {WEIGHTS_PATH}")


if __name__ == "__main__":
    main()
