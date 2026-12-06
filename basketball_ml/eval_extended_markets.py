"""
Extended Non-USA Basketball ML Evaluation on 3,861 EuroLeague & EuroCup games:
Tests Individual Team Totals, Handicaps/Spreads, and 1st Half Winners strictly OOS (2025-2026).
"""

import json
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_and_train as bt

def main():
    all_games = bt.load_or_fetch()
    played = [g for g in all_games if g["played"] and (g["hs"] + g["as"]) > 60]
    X, meta, make_x = bt.build_features(played)
    tr = np.array([g["season"] <= 2024 for g in meta])
    te = ~tr

    targets = [
        ("HOME TEAM OVER 77.5 PTS",   np.array([1 if g["hs"] >= 78 else 0 for g in meta])),
        ("HOME TEAM OVER 81.5 PTS",   np.array([1 if g["hs"] >= 82 else 0 for g in meta])),
        ("AWAY TEAM UNDER 82.5 PTS",  np.array([1 if g["as"] <= 82 else 0 for g in meta])),
        ("AWAY TEAM UNDER 78.5 PTS",  np.array([1 if g["as"] <= 78 else 0 for g in meta])),
        ("HOME HANDICAP -3.5",        np.array([1 if (g["hs"] - g["as"]) >= 4 else 0 for g in meta])),
        ("HOME HANDICAP -5.5",        np.array([1 if (g["hs"] - g["as"]) >= 6 else 0 for g in meta])),
        ("HOME HANDICAP +4.5 (SAFE)", np.array([1 if (g["hs"] - g["as"]) >= -4 else 0 for g in meta])),
        ("1ST HALF HOME WIN",         np.array([1 if g["h1"] > g["a1"] else 0 for g in meta])),
    ]

    trained = {}
    for title, y in targets:
        models, _ = bt.eval_target(X[tr], y[tr], X[te], y[te], title)
        trained[title] = models

    # Score this week's 10 upcoming EuroLeague games on the top new markets
    upcoming = [g for g in all_games if not g["played"] and g["date"] >= "2026-11-30" and g["date"] <= "2026-12-07"]
    if upcoming:
        from datetime import datetime
        print(f"\n=== THIS WEEK'S EUROLEAGUE — INDIVIDUAL TOTALS & HANDICAPS (N={len(upcoming)}) ===")
        for g in upcoming:
            d_obj = datetime.strptime(g["date"], "%Y-%m-%d").date()
            x = np.array([make_x(g["comp"], g["home_code"], g["away_code"], d_obj)], dtype=np.float64)
            p_ho77 = sum(m.predict_proba(x)[0, 1] for m in trained["HOME TEAM OVER 77.5 PTS"].values()) / 3.0
            p_au82 = sum(m.predict_proba(x)[0, 1] for m in trained["AWAY TEAM UNDER 82.5 PTS"].values()) / 3.0
            p_h35  = sum(m.predict_proba(x)[0, 1] for m in trained["HOME HANDICAP -3.5"].values()) / 3.0
            p_hp45 = sum(m.predict_proba(x)[0, 1] for m in trained["HOME HANDICAP +4.5 (SAFE)"].values()) / 3.0
            print(f"  {g['date']} | {g['home']} vs {g['away']}")
            print(f"      Home O77.5: {100*p_ho77:5.1f}% | Away U82.5: {100*p_au82:5.1f}% | Home -3.5: {100*p_h35:5.1f}% | Home +4.5: {100*p_hp45:5.1f}%")

if __name__ == "__main__":
    main()
