"""The row models.

Final model: LightGBM with the default settings of the library, trained with trader weights
(each trader weighs 1), on the 70 features. Default settings: 100 rounds, one tree per class per
round, at most 31 leaves, learning rate 0.1, at least 20 rows per leaf, no L1/L2 penalty.
"""
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeClassifier


def lightgbm(**settings):
    """LightGBM with the default settings of the library, unless stated otherwise."""
    return LGBMClassifier(random_state=0, verbose=-1, **settings)


def amf_forest(**settings):
    """The forest of the AMF benchmark. Its settings are not public: 100 trees, at least 5 rows per leaf."""
    return RandomForestClassifier(**{"n_estimators": 100, "min_samples_leaf": 5, "n_jobs": -1, "random_state": 0, **settings})


def xgboost(**settings):
    """XGBoost with its default settings (level-wise trees of depth 6, learning rate 0.3, L2 penalty 1)."""
    from xgboost import XGBClassifier

    return XGBClassifier(random_state=0, tree_method="hist", **settings)


def depth2_rule(data, seed=0):
    """The rule a regulator could write by hand: a tree of depth 2 on the median OTR and OCR of each trader.

    Trained and scored over the traders with the same 5 folds as the row models. Returns the
    probabilities of each trader (traders x classes) on traders never seen.
    """
    medians = data.table.groupby(data.trader_col)[["OTR", "OCR"]].median().reindex(data.truth.index)
    tree = make_pipeline(SimpleImputer(strategy="median"), DecisionTreeClassifier(max_depth=2, random_state=seed))
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    proba = cross_val_predict(tree, medians.to_numpy(), data.truth.to_numpy(), cv=cv, method="predict_proba")
    return pd.DataFrame(proba, index=data.truth.index)
