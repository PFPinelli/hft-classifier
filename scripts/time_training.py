"""Time to train each model once on the whole training month (70 features, trader weights).

    python scripts/time_training.py

Run it alone on the machine: other work running at the same time changes the timings.
Writes results/timing.json.
"""
import json
import os
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from hft import models
from hft.data import load_training
from hft.validation import trader_weights

REPEATS = 5
data = load_training(ROOT / "data")
w = trader_weights(data.groups)

CANDIDATES = [  # (label, model, features, weighted)
    ("LightGBM, default settings", models.lightgbm(), data.X_70, True),
    ("XGBoost, default settings", models.xgboost(), data.X_70, True),
    ("XGBoost, same trees as LightGBM", models.xgboost(grow_policy="lossguide", max_leaves=31, max_depth=0, learning_rate=0.1), data.X_70, True),
    ("Random forest of the benchmark", models.amf_forest(), data.X_70, True),
    ("LightGBM, 1 core", models.lightgbm(n_jobs=1), data.X_70, True),
    ("XGBoost, 1 core", models.xgboost(n_jobs=1), data.X_70, True),
    ("Random forest of the benchmark, 35 features, rows as they are", models.amf_forest(), data.X, False),
]

timing = {"machine": f"{platform.processor() or platform.machine()}, {os.cpu_count()} cores",
          "rows": int(len(data.y)), "repeats": REPEATS, "median seconds": {}, "all seconds": {}}
for label, model, X, weighted in CANDIDATES:
    seconds = []
    for _ in range(REPEATS):
        begin = time.perf_counter()
        model.fit(X, data.y, **({"sample_weight": w} if weighted else {}))
        seconds.append(time.perf_counter() - begin)
    timing["median seconds"][label] = float(np.median(seconds))
    timing["all seconds"][label] = [round(s, 2) for s in seconds]
    print(f"{label:65s} {np.median(seconds):6.1f} s   {np.round(seconds, 1)}", flush=True)

(ROOT / "results").mkdir(exist_ok=True)
json.dump(timing, open(ROOT / "results" / "timing.json", "w"), indent=1)
print("written results/timing.json")
