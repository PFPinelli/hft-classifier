"""Cross-validation by trader: every trader is classified by a model that never saw any of its rows.

The 86 traders are split into 5 folds that keep the class proportions; all the rows of a trader
follow it. The split is repeated for several seeds.

Set the environment variable HFT_CACHE_DIR to a folder to keep the fitted predictions on disk:
the same inputs then give the same file, and a second run is fast.
"""
import os

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold


def trader_truth(y, groups):
    """Class index of each trader."""
    return pd.Series(y).groupby(groups).first()


def trader_folds(y, groups, n_splits=5, seed=0):
    """Yield (training rows, test rows). The split is drawn over TRADERS, stratified by class."""
    traders = trader_truth(y, groups)
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for _, test_traders in cv.split(traders.index, traders.to_numpy()):
        in_test = np.isin(groups, traders.index[test_traders])
        yield np.flatnonzero(~in_test), np.flatnonzero(in_test)


def fold_numbers(y, groups, n_splits=5, seed=0):
    """Fold in which each trader is classified, for one seed."""
    fold = pd.Series(-1, index=trader_truth(y, groups).index)
    for k, (_, test) in enumerate(trader_folds(y, groups, n_splits, seed)):
        fold[np.unique(groups[test])] = k
    return fold


def trader_weights(groups):
    """Weight of each row, proportional to 1 / number of rows of its trader: every trader weighs the same.

    The label is given per trader and the models are judged per trader, so the training loss should
    count each trader once: a sum over traders of the mean loss of its rows, instead of a sum over
    rows that a trader with 10,000 rows would dominate.

    The weights are scaled to average 1 (w = N / (T * n_t), with N rows and T traders). Only their
    ratios change the loss, but LightGBM and XGBoost also ask for a minimum sum of hessians in a leaf
    (1e-3 and 1): with weights 1 / n_t, that sum would be tiny and would block most splits.
    """
    groups = pd.Series(groups)
    n_t = groups.groupby(groups).transform("size").to_numpy()
    return len(groups) / (groups.nunique() * n_t)


def out_of_fold_proba(model, X, y, groups, n_classes, seed=0, weighted=False):
    """Class probabilities of every row, given by a model that never saw the trader of the row."""
    proba = np.zeros((len(y), n_classes))
    weights = trader_weights(groups)
    for train, test in trader_folds(y, groups, 5, seed):
        fit_args = {"sample_weight": weights[train]} if weighted else {}
        fitted = clone(model).fit(X[train], y[train], **fit_args)
        proba[np.ix_(test, fitted.classes_)] = fitted.predict_proba(X[test])
    return proba


def day_split_rows(days, seed=0):
    """Known traders: (rows of a random half of the days, rows of the other days)."""
    day_codes = np.unique(days)
    first_half = np.random.default_rng(seed).permutation(day_codes)[: len(day_codes) // 2]
    return np.flatnonzero(np.isin(days, first_half)), np.flatnonzero(~np.isin(days, first_half))


def day_split_proba(model, X, y, groups, days, seed=0, weighted=False):
    """Train on half of the days, give the class probabilities of the rows of the other days.

    The same traders appear on both sides: this measures how well a model does on traders it has
    already seen, which is what the score of the challenge platform rewards.
    """
    train, test = day_split_rows(days, seed)
    fit_args = {"sample_weight": trader_weights(groups[train])} if weighted else {}
    fitted = clone(model).fit(X[train], y[train], **fit_args)
    proba = np.zeros((len(test), len(np.unique(y))))
    proba[:, fitted.classes_] = fitted.predict_proba(X[test])
    return train, test, proba


if os.environ.get("HFT_CACHE_DIR"):   # optional disk cache; nothing else changes
    import joblib

    _memory = joblib.Memory(os.environ["HFT_CACHE_DIR"], verbose=0)
    out_of_fold_proba = _memory.cache(out_of_fold_proba)
    day_split_proba = _memory.cache(day_split_proba)
