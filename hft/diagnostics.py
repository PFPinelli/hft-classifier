"""Two checks that explain the results: the fingerprint test, and the permutation importance."""
import numpy as np
import pandas as pd
from sklearn.base import clone

from . import validation
from .rules import mean_proba


def fingerprint_test(model, X, groups, y, truth, days, seeds=range(3)):
    """Can a model recognise a trader from one row? Train on half of the days, name the trader of each row of the others.

    Returns the shares of rows (and of traders, all their rows together) named correctly, the share
    obtained by always naming the most active trader, and the share of rows whose class is right
    once the trader is named.
    """
    names, code = np.unique(groups, return_inverse=True)
    class_of = truth.reindex(names).to_numpy()
    out = {"rows": [], "traders": [], "most active": [], "class": []}
    for seed in seeds:
        train, test = validation.day_split_rows(days, seed)
        fitted = clone(model).fit(X[train], code[train])
        proba = np.zeros((len(test), len(names)))
        proba[:, fitted.classes_] = fitted.predict_proba(X[test])
        named = proba.argmax(axis=1)
        out["rows"].append((named == code[test]).mean())
        out["class"].append((class_of[named] == y[test]).mean())
        out["most active"].append(np.bincount(code[test]).max() / len(test))
        per_trader = pd.DataFrame(proba).groupby(code[test]).mean()
        out["traders"].append((per_trader.to_numpy().argmax(axis=1) == per_trader.index.to_numpy()).mean())
    return {key: float(np.mean(values)) for key, values in out.items()}


def concept_of(feature):
    """Family of a feature of the challenge."""
    if feature in ("OTR", "OCR", "OMR"):
        return "Order ratios (OTR, OCR, OMR)"
    if "time_two_events" in feature:
        return "Time between two events"
    if "lifetime_cancel" in feature:
        return "Lifetime of cancelled orders"
    if "dt_TV" in feature:
        return "Delays between trades"
    return "Trading intensity and venues"


def permutation_importance(model, X_70, y, groups, feature_cols, seeds=range(2), weighted=True, seed=0):
    """Increase of the Brier score on traders never seen when a family of features is scrambled.

    A raw feature and its relative version (columns k and k + 35) are always shuffled together,
    among the rows of the test traders. Returns (importance by family, importance by feature).
    """
    n = len(feature_cols)
    columns = {}
    for k, name in enumerate(feature_cols):
        columns.setdefault(concept_of(name), []).extend([k, k + n])
        columns["feature: " + name] = [k, k + n]
    rng = np.random.default_rng(seed)
    weights = validation.trader_weights(groups)
    increase = {name: [] for name in columns}
    for s in seeds:
        for train, test in validation.trader_folds(y, groups, 5, s):
            fit_args = {"sample_weight": weights[train]} if weighted else {}
            fitted = clone(model).fit(X_70[train], y[train], **fit_args)
            truth = validation.trader_truth(y[test], groups[test])

            def brier(features):
                proba = mean_proba(fitted.predict_proba(features), groups[test])
                target = np.eye(proba.shape[1])[truth.reindex(proba.index).to_numpy()]
                return ((proba.to_numpy() - target) ** 2).sum(axis=1).mean()

            reference = brier(X_70[test])
            for name, cols in columns.items():
                shuffled = X_70[test].copy()
                shuffled[:, cols] = shuffled[rng.permutation(len(test))][:, cols]
                increase[name].append(brier(shuffled) - reference)
    importance = pd.Series({name: np.mean(values) for name, values in increase.items()})
    by_feature = importance[importance.index.str.startswith("feature: ")]
    return (importance[~importance.index.str.startswith("feature: ")].sort_values(),
            by_feature.rename(lambda s: s.replace("feature: ", "")).sort_values(ascending=False))
