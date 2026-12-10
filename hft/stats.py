"""Paired tests, bootstrap intervals and AUC.

Two models classify the same 86 traders, so the comparison is paired.
- Main test, sign-flip permutation test: one difference per trader, averaged over the splits. If
  the two models are equally good, each difference is as likely positive as negative, so the signs
  are flipped at random. With one split and right/wrong scores, it is the exact McNemar test.
- Second opinion, corrected resampled t-test (Nadeau and Bengio, 2003): the unit is the fold, and
  1/J becomes 1/J + n_test/n_train in the variance, because the training sets overlap.
- Intervals: 95% bootstrap over the traders.
"""
import numpy as np
from scipy import stats
from scipy.stats import rankdata


def p_text(p):
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def paired_test(score_a, score_b, n_draws=100_000, seed=0):
    """b against a. score_a, score_b: DataFrames with one row per split and one column per trader."""
    d = (score_b - score_a).mean(axis=0).dropna().to_numpy()
    rng = np.random.default_rng(seed)
    observed = d.mean()
    signs = rng.integers(0, 2, size=(n_draws, len(d))) * 2 - 1
    flipped = (signs * d).mean(axis=1)
    p_value = (1 + np.sum(np.abs(flipped) >= abs(observed) - 1e-12)) / (1 + n_draws)
    resampled = d[rng.integers(0, len(d), size=(10_000, len(d)))].mean(axis=1)
    low, high = np.percentile(resampled, [2.5, 97.5])
    return {"a": float(np.nanmean(score_a.mean(axis=0))), "b": float(np.nanmean(score_b.mean(axis=0))),
            "difference": float(observed), "low": float(low), "high": float(high),
            "p_value": float(p_value), "traders": len(d)}


def score_interval(score, n_draws=10_000, seed=0):
    """Mean over the traders of a per-trader score, and its 95% bootstrap interval."""
    per_trader = score.mean(axis=0).dropna().to_numpy()
    rng = np.random.default_rng(seed)
    resampled = per_trader[rng.integers(0, len(per_trader), size=(n_draws, len(per_trader)))].mean(axis=1)
    low, high = np.percentile(resampled, [2.5, 97.5])
    return float(per_trader.mean()), float(low), float(high)


def corrected_t_test(score_a, score_b, folds, n_splits=5):
    """Corrected resampled t-test of b against a. folds: one row per split, the fold of each trader."""
    differences = np.concatenate([
        (score_b.loc[split] - score_a.loc[split]).groupby(folds.loc[split]).mean().to_numpy()
        for split in score_a.index])
    n, variance = len(differences), differences.var(ddof=1)
    if variance == 0:
        return 1.0
    t = differences.mean() / np.sqrt((1 / n + 1 / (n_splits - 1)) * variance)
    return float(2 * stats.t.sf(abs(t), n - 1))


def auc(score, positive):
    """ROC AUC as the Mann-Whitney statistic (ties count for one half)."""
    ranks = rankdata(score)
    n_pos = positive.sum()
    return (ranks[positive].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * (len(score) - n_pos))
