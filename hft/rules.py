"""From the probabilities of the rows to one class per trader.

AMF thresholds (the benchmark): each row votes for its most likely class; the trader is HFT if at
least 85% of its rows vote HFT, otherwise MIX if at least 50% vote MIX, otherwise NON HFT.

Average of the probabilities (the rule of this project): average the probabilities of the rows of the trader and
take the most likely class. No threshold. The average is a robust linear pool: the rows of one
trader are strongly correlated, so a product of their probabilities would be overconfident.
"""
import numpy as np
import pandas as pd


def class_roles(classes):
    """Index of the HFT class, of the MIX class and of the NON HFT class."""
    names = [c.strip().lower() for c in classes]
    hft, mix = names.index("hft"), names.index("mix")
    return hft, mix, [k for k in range(len(classes)) if k not in (hft, mix)][0]


def vote_shares(proba, groups, n_classes):
    """Share of the rows of each trader that vote for each class."""
    votes = pd.get_dummies(proba.argmax(axis=1)).reindex(columns=range(n_classes), fill_value=0)
    return votes.groupby(groups).mean().astype(float)


def amf_thresholds(proba, groups, classes):
    """Class of each trader with the rule of the AMF benchmark."""
    hft, mix, non = class_roles(classes)
    share = vote_shares(proba, groups, len(classes))
    pred = pd.Series(non, index=share.index)
    pred[share[mix] >= 0.50] = mix
    pred[share[hft] >= 0.85] = hft
    return pred


def mean_proba(proba, groups):
    """Average probability of each class for each trader: the trader's score (not calibrated by construction)."""
    return pd.DataFrame(proba).groupby(groups).mean()
