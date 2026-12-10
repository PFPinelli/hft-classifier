"""Train the final model on the whole training month and classify the traders of the test month.

    python scripts/train_final.py

Final model: LightGBM (default settings) on the 70 features, trained with trader weights; the
class of a trader is the most likely one after averaging the probabilities of its rows.
Writes results/predictions_test_month.csv (one line per trader of the test month, with the three
scores and the class).
"""
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

import pandas as pd

from hft import models
from hft.data import load_test, load_training
from hft.rules import mean_proba
from hft.validation import trader_weights

data = load_training(ROOT / "data")
model = models.lightgbm().fit(data.X_70, data.y, sample_weight=trader_weights(data.groups))

test_traders, test_features, _ = load_test(ROOT / "data", data.feature_cols)
scores = mean_proba(model.predict_proba(test_features), test_traders)
scores.columns = [f"score {c}" for c in data.classes]
scores.index.name = "Trader"
scores["type"] = [data.classes[k] for k in scores.to_numpy().argmax(axis=1)]

(ROOT / "results").mkdir(exist_ok=True)
scores.round(4).to_csv(ROOT / "results" / "predictions_test_month.csv")
scores["type"].to_csv(ROOT / "results" / "submission.csv")   # the format of the challenge platform
print(f"{model.booster_.num_trees()} trees; classes of the {len(scores)} test traders:", scores["type"].value_counts().to_dict())
print("written results/predictions_test_month.csv and results/submission.csv")
