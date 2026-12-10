"""Read the challenge files and build the features.

One row is one trader, on one stock, during one day, with 35 features on how it trades. The class
(HFT, MIX, NON HFT) belongs to the trader: every row receives the class of its trader. The
identifiers (trader, stock, day) are never used as features.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

ID_WORDS = ("index", "unnamed", "share", "isin", "day", "date", "trader")   # identifiers, not features


def read_features(path):
    """Read a feature file. Returns the table, the trader column and the 35 feature columns."""
    table = pd.read_csv(path).replace([np.inf, -np.inf], np.nan)
    trader_col = [c for c in table.columns if "trader" in c.lower()][0]
    feature_cols = [c for c in table.columns if not any(word in c.lower() for word in ID_WORDS)
                    and pd.api.types.is_numeric_dtype(table[c])]
    return table, trader_col, feature_cols


def find_column(table, words):
    """First column whose name contains one of the words."""
    return [c for c in table.columns if any(w in c.lower() for w in words)][0]


def signed_log(x):
    """sign(x) * log(1 + |x|): shrinks the heavy tails and is defined at zero."""
    return np.sign(x) * np.log1p(np.abs(x))


def relative_features(table, feature_cols, stock_col, day_col):
    """Each feature, after a signed log, minus its mean over the traders on the same stock the same day.

    With s = sign(x) log(1 + |x|) and the cell c = (stock, day):  r = s - mean of s over the cell.
    It is the within transformation of a panel with stock-by-day fixed effects: if
    s = alpha(stock, day) + beta(trader) + noise, the subtraction removes alpha. The mean of the
    logs is the log of a geometric mean, so r reads as a log ratio to the typical trader of the day.
    Only features are used, never labels. A trader alone in its cell gets missing values.
    """
    logged = signed_log(table[feature_cols])
    cells = logged.groupby([table[stock_col], table[day_col]])
    relative = logged - cells.transform("mean")
    alone = (cells[feature_cols[0]].transform("size") < 2).to_numpy()
    relative[alone] = np.nan
    return relative.add_prefix("rel_")


def model_features(table, feature_cols, stock_col, day_col):
    """The 70 features of the final model: the 35 raw values, untransformed, and the 35 relative ones."""
    relative = relative_features(table, feature_cols, stock_col, day_col)
    return np.hstack([table[feature_cols].to_numpy(dtype=float), relative.to_numpy()])


@dataclass
class TrainingData:
    """The training month, ready for the models."""
    table: pd.DataFrame       # the file as read
    trader_col: str
    stock_col: str
    day_col: str
    feature_cols: list        # the 35 features of the challenge
    classes: list             # class names, sorted: HFT, MIX, NON HFT
    X: np.ndarray             # rows x 35 raw features
    X_70: np.ndarray          # rows x 70 features (raw + relative)
    y: np.ndarray             # class index of each row (the class of its trader)
    groups: np.ndarray        # trader of each row
    days: np.ndarray          # day of each row
    truth: pd.Series          # class index of each trader

    @property
    def n_classes(self):
        return len(self.classes)

    def class_index(self, name):
        return [c.strip().upper() for c in self.classes].index(name)


def load_training(data_dir="data"):
    """Read x_train.csv and y_train.csv."""
    table, trader_col, feature_cols = read_features(f"{data_dir}/x_train.csv")
    labels = pd.read_csv(f"{data_dir}/y_train.csv")
    label_trader_col = [c for c in labels.columns if "trader" in c.lower()][0]
    trader_label = labels.set_index(label_trader_col)[[c for c in labels.columns if c != label_trader_col][-1]]
    classes = sorted(trader_label.unique())
    stock_col, day_col = find_column(table, ("share", "isin")), find_column(table, ("day", "date"))

    y = table[trader_col].map(trader_label).map(classes.index).to_numpy()
    groups = table[trader_col].to_numpy()
    return TrainingData(
        table=table, trader_col=trader_col, stock_col=stock_col, day_col=day_col, feature_cols=feature_cols,
        classes=classes, X=table[feature_cols].to_numpy(dtype=float),
        X_70=model_features(table, feature_cols, stock_col, day_col),
        y=y, groups=groups, days=table[day_col].to_numpy(), truth=pd.Series(y).groupby(groups).first())


def load_test(data_dir, feature_cols):
    """Read x_test.csv. Returns the trader of each row and the 70 features.

    The relative features are computed inside the test file: each trader is compared with the
    traders of the test month on the same stock the same day.
    """
    table, trader_col, _ = read_features(f"{data_dir}/x_test.csv")
    stock_col, day_col = find_column(table, ("share", "isin")), find_column(table, ("day", "date"))
    return table[trader_col].to_numpy(), model_features(table, feature_cols, stock_col, day_col), table
