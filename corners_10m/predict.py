"""
First 10 Minutes (00:00 - 09:59) Corners: Under(1.5) Predictor & Acca Builder.

Combines:
  1. Live goka.ng BetConstruct odds (10m U1.5/U0.5, FT Corners line, 1X2, Goals O/U 2.5)
  2. Live RatingBet Under 9.5 Corners %
  3. Optional TotalCorner .har / .html files (--tc path1 path2 ...)
  4. Cached ESPN recent 0-10 min team corner history

Usage:
  python predict.py                    # Scan next 2 days (today + tomorrow)
  python predict.py --days 1           # Today only (next 24h)
  python predict.py --sync-espn 10     # Refresh last 10 days of ESPN 0-10m history
  python predict.py --tc ../www.totalcorner.com13.har
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
from itertools import combinations
from pathlib import Path

import sources

WEIGHTS_PATH = Path(__file__).resolve().parent / "model_weights.json"
# Default Negative Binomial dispersion parameter (overridden by model_weights.json when trained)
NB_K = 2.2


def load_trained_weights() -> dict | None:
    if not WEIGHTS_PATH.exists():
        return None
    try:
        return json.loads(WEIGHTS_PATH.read_text(encoding="utf-8"))
    except Exception:
        return None


def logistic_predict(weights: list[float], rb_under_pct: int | None, avg_c10: float, avg_ft: float, avg_burst: float) -> float:
    has_rb = 1.0 if rb_under_pct is not None else 0.0
    rb_val = float(rb_under_pct) if rb_under_pct is not None else 35.0
    feats = [
        1.0,
        (rb_val - 40.0) / 15.0,
        has_rb,
        (avg_c10 - 0.85) / 0.35,
        (avg_ft - 9.5) / 2.0,
        (avg_burst - 0.22) / 0.15,
    ]
    z = sum(w * x for w, x in zip(weights, feats))
    z = max(-20.0, min(20.0, z))
    return 1.0 / (1.0 + math.exp(-z))


def nb_probs(lam: float, k: float = NB_K) -> tuple[float, float]:
    """Returns (P(X == 0), P(X <= 1)) under Negative Binomial(mean=lam, dispersion=k)."""
    lam = max(0.15, min(2.5, lam))
    p = k / (k + lam)
    p0 = p ** k
    p1 = k * (1.0 - p) * p0
    return p0, min(0.98, p0 + p1)


def devig_two_way(odds_a: float | None, odds_b: float | None) -> float | None:
    if not odds_a or not odds_b or odds_a <= 1.0 or odds_b <= 1.0:
        return None
    ia, ib = 1.0 / odds_a, 1.0 / odds_b
    return ia / (ia + ib)


def fair_ft_corners(line: float | None, u_odds: float | None, o_odds: float | None) -> float:
    if line is None:
        return 9.5
    p_u = devig_two_way(u_odds, o_odds)
    if p_u is None:
        return line
    # Shift line slightly by where true 50/50 sits (~1 corner per 0.14 prob shift)
    return line + (0.50 - p_u) * 3.5


def score_fixture(
    f: dict,
    rb: dict | None,
    tc: dict | None,
    h_hist: dict | None,
    a_hist: dict | None,
    trained: dict | None = None,
) -> dict:
    flags: list[str] = []

    # 1. Base 0-10' expected corners from BetConstruct FT Corners line
    ft_fair = fair_ft_corners(f["ft_corners_line"], f["ft_corners_u_odds"], f["ft_corners_o_odds"])
    lam = ft_fair * 0.092

    # 2. Heavy home favorite blitz adjustment
    w1 = f.get("w1_odds")
    if w1 is not None and w1 < 1.35:
        lam *= 1.16
        flags.append("HEAVY_HOME_FAV")
    elif w1 is not None and w1 < 1.50:
        lam *= 1.08
        flags.append("STRONG_HOME_FAV")
    elif w1 is not None and f.get("w2_odds") is not None and abs(w1 - f["w2_odds"]) < 1.2:
        lam *= 0.96  # Tight, balanced match

    # 3. Goals tempo adjustment
    go25 = f.get("goals_o25_odds")
    gu25 = f.get("goals_u25_odds")
    if go25 is not None and go25 < 1.65:
        lam *= 1.07
        flags.append("HIGH_TEMPO_GOALS")
    elif gu25 is not None and gu25 < 1.75:
        lam *= 0.93
        flags.append("LOW_TEMPO_GOALS")

    # 4. RatingBet Under 8.5 % signal
    rb_u = rb["under_pct"] if rb else None
    if rb_u is not None:
        if rb_u >= 48:
            lam *= 0.86
            flags.append(f"RB8.5_STRONG_UNDER({rb_u}%)")
        elif rb_u >= 42:
            lam *= 0.92
            flags.append(f"RB8.5_UNDER({rb_u}%)")
        elif rb_u < 30:
            lam *= 1.12
            flags.append(f"RB8.5_OVER({100-rb_u}%)")

    # 5. TotalCorner Under % signal (if provided)
    tc_u = None
    if tc and tc.get("tip") == "Under":
        tc_u = tc["under_pct"]
        if tc_u >= 65:
            lam *= 0.84
            flags.append(f"TC_VERY_STRONG_UNDER({tc_u}%)")
        elif tc_u >= 60:
            lam *= 0.88
            flags.append(f"TC_STRONG_UNDER({tc_u}%)")
        else:
            lam *= 0.95
            flags.append(f"TC_UNDER({tc_u}%)")
    elif tc and tc.get("tip") == "Over":
        flags.append(f"TC_OVER({tc['over_pct']}%)")

    # 6. ESPN recent 0-10' team history shrinkage
    hist_samples = []
    if h_hist:
        hist_samples.append((h_hist["avg_c10"], h_hist["n"]))
    if a_hist:
        hist_samples.append((a_hist["avg_c10"], a_hist["n"]))
    if hist_samples:
        tot_n = sum(n for _, n in hist_samples)
        emp_avg = sum(avg * n for avg, n in hist_samples) / tot_n
        prior_n = 8.0
        lam = (lam * prior_n + emp_avg * tot_n) / (prior_n + tot_n)

    # 7. Compute Negative Binomial + Trained Logistic probabilities & blend with de-vigged BetConstruct market
    nb_k = float(trained["nb_k"]) if trained and "nb_k" in trained else NB_K
    p0_nb, p15_nb = nb_probs(lam, k=nb_k)
    mkt_p15 = devig_two_way(f.get("u15_odds"), f.get("o15_odds"))
    mkt_p05 = devig_two_way(f.get("u05_odds"), f.get("o05_odds"))

    if trained and "w15" in trained:
        emp_c10 = (
            ((h_hist["avg_c10"] if h_hist else 0.85) + (a_hist["avg_c10"] if a_hist else 0.85)) / 2.0
        )
        emp_burst = (
            (((1.0 - h_hist["u15_rate"]) if h_hist else 0.22) + ((1.0 - a_hist["u15_rate"]) if a_hist else 0.22)) / 2.0
        )
        p15_lr = logistic_predict(trained["w15"], rb_u, emp_c10, ft_fair, emp_burst)
        p05_lr = logistic_predict(trained["w05"], rb_u, emp_c10, ft_fair, emp_burst)
        p_u15 = (0.40 * p15_lr + 0.30 * p15_nb + 0.30 * mkt_p15) if mkt_p15 is not None else (0.55 * p15_lr + 0.45 * p15_nb)
        p_u05 = (0.40 * p05_lr + 0.30 * p0_nb + 0.30 * mkt_p05) if mkt_p05 is not None else (0.55 * p05_lr + 0.45 * p0_nb)
    else:
        p_u15 = (0.55 * p15_nb + 0.45 * mkt_p15) if mkt_p15 is not None else p15_nb
        p_u05 = (0.55 * p0_nb + 0.45 * mkt_p05) if mkt_p05 is not None else p0_nb

    u15_odds = f["u15_odds"]
    ev_u15 = p_u15 * u15_odds - 1.0
    ev_u05 = (p_u05 * f["u05_odds"] - 1.0) if f.get("u05_odds") else None

    # 8. Assign Tier
    heavy_fav = "HEAVY_HOME_FAV" in flags
    rb_strongly_over = rb_u is not None and rb_u < 32
    high_line = f["ft_corners_line"] is not None and f["ft_corners_line"] > 10.0

    if p_u15 >= 0.805 and not heavy_fav and not rb_strongly_over and not high_line:
        tier = "A_SAFE"
    elif p_u15 >= 0.780 and not heavy_fav and not rb_strongly_over:
        tier = "B_GOOD"
    else:
        tier = "SKIP"

    return {
        **f,
        "ft_fair": round(ft_fair, 2),
        "lam_10m": round(lam, 3),
        "rb_under_pct": rb_u,
        "tc_under_pct": tc_u,
        "model_p_u15": round(p_u15, 4),
        "model_p_u05": round(p_u05, 4),
        "ev_u15": round(ev_u15, 4),
        "ev_u05": round(ev_u05, 4) if ev_u05 is not None else None,
        "tier": tier,
        "flags": flags,
    }


def build_accas(picks: list[dict], sizes=(2, 3, 4)) -> dict[int, list[dict]]:
    """Builds best non-overlapping accumulators ranked by hit probability & EV."""
    eligible = [p for p in picks if p["tier"] in ("A_SAFE", "B_GOOD")]
    # Sort by model_p_u15 descending
    eligible.sort(key=lambda x: (-x["model_p_u15"], -x["ev_u15"]))
    pool = eligible[:10]

    accas: dict[int, list[dict]] = {}
    for k in sizes:
        if len(pool) < k:
            continue
        best_combos = []
        for combo in combinations(pool, k):
            comb_odds = math.prod(c["u15_odds"] for c in combo)
            comb_prob = math.prod(c["model_p_u15"] for c in combo)
            comb_ev = comb_prob * comb_odds - 1.0
            # Score balances high hit probability (crucial for accas) + EV
            score = comb_prob * 0.7 + max(0.0, comb_ev) * 0.3
            best_combos.append({
                "legs": combo,
                "odds": round(comb_odds, 2),
                "prob": round(comb_prob, 4),
                "ev": round(comb_ev, 4),
                "score": score,
            })
        best_combos.sort(key=lambda x: -x["score"])
        accas[k] = best_combos[:2]
    return accas


def log_predictions(scored: list[dict]) -> int:
    conn = sources.init_db()
    now_iso = datetime.datetime.utcnow().isoformat(timespec="seconds") + "Z"
    saved = 0
    for p in scored:
        if p["tier"] == "SKIP":
            continue
        conn.execute(
            """
            INSERT OR REPLACE INTO predictions
            (created_at, game_id, kickoff_utc, region, competition, home, away,
             u15_odds, u05_odds, ft_corners_line, rb_under_pct, tc_under_pct,
             model_p_u15, ev_u15, tier)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                now_iso,
                p["game_id"],
                p["kickoff_utc"],
                p["region"],
                p["competition"],
                p["home"],
                p["away"],
                p["u15_odds"],
                p["u05_odds"],
                p["ft_corners_line"],
                p["rb_under_pct"],
                p["tc_under_pct"],
                p["model_p_u15"],
                p["ev_u15"],
                p["tier"],
            ),
        )
        saved += 1
    conn.commit()
    conn.close()
    return saved


def main():
    parser = argparse.ArgumentParser(description="First 10 Minutes Corners Under(1.5) Predictor & Acca Builder")
    parser.add_argument("--days", type=int, default=2, help="Days ahead to scan on BetConstruct (default: 2)")
    parser.add_argument("--sync-espn", type=int, default=0, help="Sync last N days of ESPN 0-10m corner history")
    parser.add_argument("--tc", nargs="*", default=[], help="Optional TotalCorner .har/.html file(s)")
    parser.add_argument("--elite", action="store_true", help="Strict P >= 80%% Rollover mode (only elite legs)")
    parser.add_argument("--no-log", action="store_true", help="Do not log picks to SQLite")
    args = parser.parse_args()

    if args.sync_espn > 0:
        print(f"Syncing last {args.sync_espn} days of ESPN 0-10' corner history...")
        added = sources.sync_espn_history(args.sync_espn)
        print(f"  Added {added} matches to local cache.")

    print(f"1. Fetching live goka.ng BetConstruct 10m Corners Under(1.5) (next {args.days} days)...")
    bc_fixtures = sources.fetch_betconstruct(args.days)
    print(f"   Found {len(bc_fixtures)} fixtures with 10m U1.5 open.")

    today = datetime.date.today()
    rb_dates = [(today + datetime.timedelta(days=d)).isoformat() for d in range(args.days + 1)]
    print(f"2. Fetching RatingBet Under 8.5 Corners for {', '.join(rb_dates)}...")
    rb_list = sources.fetch_ratingbet(rb_dates, line="8-5")
    print(f"   Loaded {len(rb_list)} RatingBet predictions.")

    print(f"3. Fetching & snapshotting SmartBet Under 8.5/9.5 Corners (next {args.days} days)...")
    sb_list = sources.fetch_smartbet_corners(days_ahead=args.days)
    print(f"   Loaded & snapshotted {len(sb_list)} SmartBet predictions.")

    tc_list = []
    for path in args.tc:
        loaded = sources.load_totalcorner_file(path)
        tc_list.extend(loaded)
        print(f"   Loaded {len(loaded)} TotalCorner tips from {path}.")

    trained = load_trained_weights()
    if trained:
        print(f"4. Loaded trained model weights ({trained['train_n']} train / {trained['test_n']} test, NB k={trained['nb_k']}).")

    conn = sources.init_db()
    scored = []
    for f in bc_fixtures:
        rb = sources.match_fixture(f["home"], f["away"], rb_list)
        tc = sources.match_fixture(f["home"], f["away"], tc_list) if tc_list else None
        sb_cands = [s for s in sb_list if s["home"] and sources.match_fixture(f["home"], f["away"], [s]) is not None]
        sb = max(sb_cands, key=lambda x: (x["line"] == "8.5", x["prob"])) if sb_cands else None
        h_hist = sources.get_team_10m_stats(conn, f["home"])
        a_hist = sources.get_team_10m_stats(conn, f["away"])
        row = score_fixture(f, rb, tc, h_hist, a_hist, trained=trained)
        row["sb"] = sb
        scored.append(row)
    conn.close()

    scored.sort(key=lambda x: (-x["model_p_u15"], -x["ev_u15"]))

    if args.elite:
        elite = [p for p in scored if p["model_p_u15"] >= 0.80 and p["tier"] != "SKIP"]
        print(f"\n=== ELITE ROLLOVER PICKS (Strict P >= 80.0% | {len(elite)} of {len(scored)} fixtures) ===")
        by_day: dict[str, list[dict]] = {}
        for p in elite:
            by_day.setdefault(p["kickoff_utc"][:10], []).append(p)
        cum_odds = 1.0
        for day, items in sorted(by_day.items()):
            day_odds = math.prod(x["u15_odds"] for x in items)
            cum_odds *= day_odds
            print(f"\n  [{day}] Slate Odds: {day_odds:.2f} | Cumulative Rollover: {cum_odds:.2f}x")
            for p in items:
                rb_s = f"RB8.5={p['rb_under_pct']}%" if p["rb_under_pct"] is not None else "RB=--"
                sb_s = f"SB=U{p['sb']['line']}:{p['sb']['prob']}%" if p.get("sb") else "SB=--"
                print(
                    f"    - {p['kickoff_utc'][11:16]} UTC | {p['region']} - {p['competition']} | "
                    f"{p['home']} vs {p['away']} | U1.5 @ {p['u15_odds']:.2f} | "
                    f"P={p['model_p_u15']*100:.1f}% | FT={p['ft_corners_line']} | {rb_s} | {sb_s}"
                )
        if cum_odds > 1.0:
            legs_needed = math.ceil(math.log(20.0) / math.log(1.23))
            print(f"\n  20x Rollover Target: ~{legs_needed} consecutive P>=80% legs (@ ~1.23 avg odds, e.g. 5-6 slates of 2-3 legs).")
    else:
        tier_a = [p for p in scored if p["tier"] == "A_SAFE"]
        tier_b = [p for p in scored if p["tier"] == "B_GOOD"]

        print(f"\n=== QUALIFYING PICKS (Tier A Safe: {len(tier_a)} | Tier B Good: {len(tier_b)} | Skipped: {len(scored)-len(tier_a)-len(tier_b)}) ===")
        for p in tier_a + tier_b:
            rb_s = f"RB8.5={p['rb_under_pct']}%" if p["rb_under_pct"] is not None else "RB=--"
            sb_s = f"SB=U{p['sb']['line']}:{p['sb']['prob']}%" if p.get("sb") else "SB=--"
            ft_s = f"FT={p['ft_corners_line']}" if p["ft_corners_line"] is not None else "FT=--"
            flg = " ".join(p["flags"])
            print(
                f"  [{p['tier']:6s}] {p['kickoff_utc'][:16]} | {p['region']} - {p['competition']} | "
                f"{p['home']} vs {p['away']} | U1.5 @ {p['u15_odds']:.2f} | "
                f"P(U1.5)={p['model_p_u15']*100:.1f}% | EV={p['ev_u15']*100:+.1f}% | {ft_s} | {rb_s} | {sb_s} | {flg}"
            )

        accas = build_accas(scored)
        print("\n=== RECOMMENDED UNDER(1.5) 10-MIN CORNERS ACCAS ===")
        for k, combos in accas.items():
            if not combos:
                continue
            top = combos[0]
            print(f"\n  [{k}-FOLD ACCA] Combined Odds: {top['odds']:.2f} | Est. Hit Rate: {top['prob']*100:.1f}% | Est. EV: {top['ev']*100:+.1f}%")
            for leg in top["legs"]:
                print(
                    f"    - {leg['kickoff_utc'][:16]} | {leg['home']} vs {leg['away']} "
                    f"({leg['region']} - {leg['competition']}) | U1.5 @ {leg['u15_odds']:.2f} (P={leg['model_p_u15']*100:.1f}%)"
                )

    if not args.no_log:
        saved = log_predictions(scored)
        print(f"\nLogged {saved} qualifying picks to {sources.DB_PATH}")


if __name__ == "__main__":
    main()
