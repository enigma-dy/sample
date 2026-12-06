import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_and_train as bt
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

all_games = bt.load_or_fetch()
played = [g for g in all_games if g["played"] and (g["hs"] + g["as"]) > 60]
X, meta, _ = bt.build_features(played)
tr = np.array([g["season"] <= 2024 for g in meta])
te = ~tr

lines = [
    ("FT Over 145.5", np.array([1 if (g["hs"] + g["as"]) >= 146 else 0 for g in meta])),
    ("FT Over 150.5", np.array([1 if (g["hs"] + g["as"]) >= 151 else 0 for g in meta])),
    ("FT Over 155.5", np.array([1 if (g["hs"] + g["as"]) >= 156 else 0 for g in meta])),
    ("FT Over 160.5", np.array([1 if (g["hs"] + g["as"]) >= 161 else 0 for g in meta])),
    ("FT Over 165.5", np.array([1 if (g["hs"] + g["as"]) >= 166 else 0 for g in meta])),
    ("FT Over 170.5", np.array([1 if (g["hs"] + g["as"]) >= 171 else 0 for g in meta])),
    ("1H Over 72.5",  np.array([1 if (g["h1"] + g["a1"]) >= 73 else 0 for g in meta])),
    ("1H Over 75.5",  np.array([1 if (g["h1"] + g["a1"]) >= 76 else 0 for g in meta])),
    ("1H Over 78.5",  np.array([1 if (g["h1"] + g["a1"]) >= 79 else 0 for g in meta])),
    ("1H Over 80.5",  np.array([1 if (g["h1"] + g["a1"]) >= 81 else 0 for g in meta])),
]

print(f"{'Over Line':<15} | {'AUC':>6} | {'Base':>6} | {'Top 50%':>8} | {'Top 25%':>8} | {'Top 10%':>8} | {'Top 5%':>8}")
print("-" * 78)
for name, y in lines:
    mdls = [
        make_pipeline(StandardScaler(), LogisticRegression(C=0.25, max_iter=1000)),
        HistGradientBoostingClassifier(max_depth=3, learning_rate=0.03, max_iter=100, min_samples_leaf=30, l2_regularization=2.0, random_state=42),
        RandomForestClassifier(n_estimators=200, max_depth=5, min_samples_leaf=25, random_state=42, n_jobs=-1),
    ]
    ps = []
    for m in mdls:
        m.fit(X[tr], y[tr])
        ps.append(m.predict_proba(X[te])[:, 1])
    ens = sum(ps) / 3.0
    auc = roc_auc_score(y[te], ens)
    order = np.argsort(-ens)
    base = 100 * y[te].mean()
    t50 = 100 * y[te][order[:int(len(y[te])*0.50)]].mean()
    t25 = 100 * y[te][order[:int(len(y[te])*0.25)]].mean()
    t10 = 100 * y[te][order[:int(len(y[te])*0.10)]].mean()
    t05 = 100 * y[te][order[:int(len(y[te])*0.05)]].mean()
    print(f"{name:<15} | {auc:6.4f} | {base:5.1f}% | {t50:7.1f}% | {t25:7.1f}% | {t10:7.1f}% | {t05:7.1f}%")
