"""Chronological train/test backtest on Gokabet BetConstruct's universally available
pre-match 10-minute markets:
  1. First 10 Minutes (00:00-09:59) Goals Under 0.5        (typical Gokabet odds: 1.18-1.31)
  2. First 10 Minutes (00:00-09:59) Yellow Cards Under 0.5 (typical Gokabet odds: 1.07-1.13)
  3. First 10 Minutes (00:00-09:59) Corners Under 1.5      (typical Gokabet odds: 1.26-1.35)
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

DATA_PATH = Path("whoscored_goka_dataset.csv")
SPLIT_DATE = "2026-11-01"


def _shrunk(vals: list[float], prior: float, k: float = 5.0) -> float:
    return prior if not vals else (sum(vals) + k * prior) / (len(vals) + k)


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values("date_utc").reset_index(drop=True).copy()
    df["date_dt"] = pd.to_datetime(df["date_utc"], utc=True)

    team_hist = defaultdict(list)
    ref_hist = defaultdict(list)
    league_hist = defaultdict(list)

    rows = []
    for _, r in df.iterrows():
        lg = r["league"]
        ht, at = r["home_team"], r["away_team"]
        ref = r["referee"] if pd.notna(r["referee"]) else ""

        lh = league_hist[lg]
        lg_g10 = _shrunk([x["g10"] for x in lh], 0.78, k=10)
        lg_yc10 = _shrunk([x["yc10"] for x in lh], 0.89, k=10)
        lg_yc_tot = _shrunk([x["tot_yc"] for x in lh], 4.0, k=10)

        def ts(t: str) -> dict:
            th = team_hist[t]
            return {
                "n": len(th),
                "g10": _shrunk([x["g10"] for x in th], lg_g10, k=6),
                "yc10": _shrunk([x["yc10"] for x in th], lg_yc10, k=6),
                "goals_for": _shrunk([x["gf"] for x in th], 1.4, k=4),
                "goals_ag": _shrunk([x["ga"] for x in th], 1.4, k=4),
                "shots_10m": _shrunk([x["s10"] for x in th], 1.1, k=4),
                "box_10m": _shrunk([x["box10"] for x in th], 2.5, k=4),
                "cards": _shrunk([x["cards"] for x in th], 2.0, k=4),
                "fouls_10m": _shrunk([x["f10"] for x in th], 1.5, k=4),
                "fouls": _shrunk([x["fouls"] for x in th], 11.5, k=4),
            }

        hs, as_ = ts(ht), ts(at)
        rh = ref_hist[ref]
        ref_yc = _shrunk([x["tot_yc"] for x in rh], lg_yc_tot, k=6)
        ref_yc10 = _shrunk([x["yc10"] for x in rh], lg_yc10, k=6)

        rows.append({
            "date_dt": r["date_dt"],
            "league": lg,
            "min_games": min(hs["n"], as_["n"]),
            "is_pl": int(lg == "ENG-Premier League"),
            "is_laliga": int(lg == "ESP-La Liga"),
            "is_ligue1": int(lg == "FRA-Ligue 1"),
            "is_bundesliga": int(lg == "GER-Bundesliga"),
            "is_seriea": int(lg == "ITA-Serie A"),
            "lg_g10": lg_g10,
            "lg_yc10": lg_yc10,
            "sum_g10": hs["g10"] + as_["g10"],
            "sum_goals": hs["goals_for"] + hs["goals_ag"] + as_["goals_for"] + as_["goals_ag"],
            "sum_shots_10m": hs["shots_10m"] + as_["shots_10m"],
            "sum_box_10m": hs["box_10m"] + as_["box_10m"],
            "sum_yc10": hs["yc10"] + as_["yc10"],
            "sum_cards": hs["cards"] + as_["cards"],
            "sum_fouls_10m": hs["fouls_10m"] + as_["fouls_10m"],
            "sum_fouls": hs["fouls"] + as_["fouls"],
            "ref_yc": ref_yc,
            "ref_yc10": ref_yc10,
            "goals_u05_10m": int(r["goals_u05_10m"]),
            "yellows_u05_10m": int(r["yellows_u05_10m"]),
        })

        team_hist[ht].append({
            "g10": r["goals_u05_10m"], "yc10": r["yellows_u05_10m"],
            "gf": r["h_goals"], "ga": r["a_goals"], "s10": r["h_shots_10m"],
            "box10": r["h_box_10m"], "cards": r["h_cards"], "f10": r["h_fouls_10m"], "fouls": r["h_fouls"],
        })
        team_hist[at].append({
            "g10": r["goals_u05_10m"], "yc10": r["yellows_u05_10m"],
            "gf": r["a_goals"], "ga": r["h_goals"], "s10": r["a_shots_10m"],
            "box10": r["a_box_10m"], "cards": r["a_cards"], "f10": r["a_fouls_10m"], "fouls": r["a_fouls"],
        })
        if ref:
            ref_hist[ref].append({"tot_yc": r["tot_yellows"], "yc10": r["yellows_u05_10m"]})
        league_hist[lg].append({"g10": r["goals_u05_10m"], "yc10": r["yellows_u05_10m"], "tot_yc": r["tot_yellows"]})

    return pd.DataFrame(rows)


def main() -> None:
    df = build_features(pd.read_csv(DATA_PATH))
    tr = df[(df["date_dt"] < pd.Timestamp(SPLIT_DATE, tz="UTC")) & (df["min_games"] >= 1)]
    te = df[df["date_dt"] >= pd.Timestamp(SPLIT_DATE, tz="UTC")]
    print(f"Gokabet 10m Markets Backtest | Train={len(tr)} | Test={len(te)}")

    specs = [
        ("10m Goals U0.5", "goals_u05_10m", ["is_pl", "is_laliga", "is_ligue1", "is_bundesliga", "is_seriea", "sum_g10", "sum_goals", "sum_shots_10m", "sum_box_10m"], 1.24),
        ("10m Yellow Cards U0.5", "yellows_u05_10m", ["is_pl", "is_laliga", "is_ligue1", "is_bundesliga", "is_seriea", "lg_yc10", "sum_yc10", "sum_cards", "sum_fouls_10m", "sum_fouls", "ref_yc", "ref_yc10"], 1.10),
    ]
    for title, target, cols, typ_odds in specs:
        y_tr, y_te = tr[target].values, te[target].values
        p_const = np.full(len(y_te), y_tr.mean())
        lr = Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(C=0.05, max_iter=1000))])
        rf = RandomForestClassifier(n_estimators=400, max_depth=3, min_samples_leaf=15, random_state=42)
        lr.fit(tr[cols].values, y_tr)
        rf.fit(tr[cols].values, y_tr)
        p_lr = lr.predict_proba(te[cols].values)[:, 1]
        p_rf = rf.predict_proba(te[cols].values)[:, 1]
        p_ens = 0.5 * p_lr + 0.5 * p_rf

        print(f"\n=== {title} (Train={y_tr.mean()*100:.1f}%, Test={y_te.mean()*100:.1f}%, typ odds={typ_odds:.2f}, BE={100/typ_odds:.1f}%) ===")
        for nm, p in [("Const", p_const), ("LogReg", p_lr), ("RF", p_rf), ("Blend", p_ens)]:
            auc = roc_auc_score(y_te, p)
            brier = brier_score_loss(y_te, p)
            order = np.argsort(-p)
            t25 = y_te[order[: max(1, int(0.25 * len(y_te)))]].mean() * 100
            t40 = y_te[order[: max(1, int(0.40 * len(y_te)))]].mean() * 100
            print(f"  {nm:8s} | AUC={auc:.3f} Brier={brier:.4f} | Top25%={t25:5.1f}% (fair {100/t25:.2f}) | Top40%={t40:5.1f}% (fair {100/t40:.2f})")


if __name__ == "__main__":
    main()
