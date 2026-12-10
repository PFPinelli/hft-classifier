"""Scores of a model on traders never seen, and paired comparisons between two models.

An Experiment holds the training month and the splits. For a row model it collects, for every
split, the probabilities of all the rows given by models that never saw their trader; a rule then
gives one class per trader. A result is a dict:

    scores        (splits, traders, classes)  mean probabilities (or vote shares for the AMF rule)
    pred          (splits, traders)           predicted class
    correct       DataFrame splits x traders  1 if the trader is in the right class
    brier         DataFrame splits x traders  Brier score of the trader (None for a rule without probabilities)
    brier_values  same, always filled
    matrix        (classes, classes)          confusion matrix, averaged over the splits
"""
import time

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from . import rules, stats, validation


class Experiment:
    def __init__(self, data, seeds=range(10), n_splits=5):
        self.data = data
        self.seeds = list(seeds)
        self.n_splits = n_splits
        self.truth = data.truth
        self.t = data.truth.to_numpy()
        self.n_traders = len(self.t)
        self.HFT, self.MIX, self.NON = rules.class_roles(data.classes)
        self.folds = pd.DataFrame({s: validation.fold_numbers(data.y, data.groups, n_splits, s) for s in self.seeds}).T
        self.fit_seconds = {}      # wall time of all the fits of a model, when they were computed here

    # ------------------------------------------------------------------ row probabilities
    def row_runs(self, model, features, weighted=False, name=None):
        """{seed: row probabilities on traders never seen}. 5 folds x len(seeds) fits."""
        start = time.perf_counter()
        runs = {s: validation.out_of_fold_proba(model, features, self.data.y, self.data.groups,
                                                self.data.n_classes, seed=s, weighted=weighted) for s in self.seeds}
        if name:
            self.fit_seconds[name] = time.perf_counter() - start
        return runs

    # ------------------------------------------------------------------ one class per trader
    def from_scores(self, scores, pred, with_brier=True):
        frame = lambda values: pd.DataFrame(values, index=self.seeds, columns=self.truth.index)
        brier = ((scores - np.eye(self.data.n_classes)[self.t]) ** 2).sum(axis=2)
        return {"scores": scores, "pred": pred, "correct": frame((pred == self.t).astype(float)),
                "brier": frame(brier) if with_brier else None, "brier_values": frame(brier),
                "matrix": np.mean([confusion_matrix(self.t, p, labels=range(self.data.n_classes)) for p in pred], axis=0)}

    def evaluate(self, runs, rule="mean"):
        """rule = "mean" (average of the probabilities) or "votes" (AMF thresholds)."""
        groups, classes, scores, pred = self.data.groups, self.data.classes, [], []
        for s in self.seeds:
            if rule == "votes":
                scores.append(rules.vote_shares(runs[s], groups, len(classes)).reindex(self.truth.index).to_numpy(dtype=float))
                pred.append(rules.amf_thresholds(runs[s], groups, classes).reindex(self.truth.index).to_numpy())
            else:
                scores.append(rules.mean_proba(runs[s], groups).reindex(self.truth.index).to_numpy())
                pred.append(scores[-1].argmax(axis=1))
        return self.from_scores(np.array(scores), np.array(pred), with_brier=rule != "votes")

    def trader_runs(self, probabilities):
        """Same result for a model that classifies traders directly. probabilities: {seed: traders x classes}."""
        scores = np.array([probabilities[s].reindex(self.truth.index).to_numpy() for s in self.seeds])
        return self.from_scores(scores, scores.argmax(axis=2))

    def majority(self):
        k = self.truth.value_counts().idxmax()
        scores = np.tile(np.eye(self.data.n_classes)[k], (len(self.seeds), self.n_traders, 1))
        return self.from_scores(scores, scores.argmax(axis=2), with_brier=False)

    # ------------------------------------------------------------------ scores
    def per_trader(self, result):
        """One number per trader and per split for the scores that are averages over the traders."""
        weight = self.n_traders / (self.data.n_classes * np.bincount(self.t)[self.t])   # each class weighs the same
        return {"accuracy": result["correct"], "balanced accuracy": result["correct"] * weight,
                "Brier score": result["brier_values"]}

    def recall(self, result, k):
        return float(np.mean([(p[self.t == k] == k).mean() for p in result["pred"]]))

    def summary(self, result):
        """The line of the results table: accuracy with its interval, balanced accuracy, recalls, AUC, Brier."""
        mean, low, high = stats.score_interval(result["correct"])
        n_hft = int((self.t == self.HFT).sum())
        return {"accuracy": mean, "accuracy low": low, "accuracy high": high,
                "balanced accuracy": float(np.mean([self.recall(result, k) for k in range(self.data.n_classes)])),
                "HFT recall": self.recall(result, self.HFT), "MIX recall": self.recall(result, self.MIX),
                "NON HFT recall": self.recall(result, self.NON),
                "HFT found": self.recall(result, self.HFT) * n_hft,
                "AUC HFT": float(np.mean([stats.auc(s[:, self.HFT], self.t == self.HFT) for s in result["scores"]])),
                "Brier score": float(result["brier_values"].mean(axis=0).mean())}

    # ------------------------------------------------------------------ paired comparisons
    def compare(self, a, b):
        """b against a, on the 86 traders: accuracy (in traders), balanced accuracy, Brier score."""
        n = self.n_traders
        A, B = self.per_trader(a), self.per_trader(b)
        accuracy = stats.paired_test(A["accuracy"], B["accuracy"])
        balanced = stats.paired_test(A["balanced accuracy"], B["balanced accuracy"])
        out = {"gain (traders)": accuracy["difference"] * n,
               "gain low": accuracy["low"] * n, "gain high": accuracy["high"] * n,
               "p accuracy": accuracy["p_value"],
               "p accuracy, Nadeau-Bengio": stats.corrected_t_test(A["accuracy"], B["accuracy"], self.folds, self.n_splits),
               "balanced accuracy (points)": 100 * balanced["difference"], "p balanced accuracy": balanced["p_value"]}
        if a["brier"] is not None and b["brier"] is not None:
            brier = stats.paired_test(a["brier"], b["brier"])
            out.update({"Brier a": brier["a"], "Brier b": brier["b"], "p Brier": brier["p_value"],
                        "p Brier, Nadeau-Bengio": stats.corrected_t_test(a["brier"], b["brier"], self.folds, self.n_splits)})
        return out

    def compare_hft_recall(self, a, b):
        """b against a on the HFT traders only (paired permutation test)."""
        hft = self.truth.index[self.t == self.HFT]
        test = stats.paired_test(a["correct"][hft], b["correct"][hft])
        k = len(hft)
        return {"gain (HFT traders)": test["difference"] * k, "low": test["low"] * k, "high": test["high"] * k,
                "p": test["p_value"],
                "only b finds": float(((b["correct"][hft] == 1) & (a["correct"][hft] == 0)).sum(axis=1).mean()),
                "only a finds": float(((b["correct"][hft] == 0) & (a["correct"][hft] == 1)).sum(axis=1).mean())}

    # ------------------------------------------------------------------ value for the user
    def found_in_top(self, result, reviewed, rows=None):
        """HFT traders among the `reviewed` highest HFT scores, averaged over the splits (ties at the cut shared)."""
        rows = np.arange(self.n_traders) if rows is None else rows
        is_hft = self.t[rows] == self.HFT
        counts = []
        for scores in result["scores"]:
            score = scores[rows, self.HFT]
            cut = np.sort(score)[::-1][reviewed - 1]
            above, tied = score > cut, score == cut
            counts.append(is_hft[above].sum() + (reviewed - above.sum()) * is_hft[tied].mean())
        return float(np.mean(counts))

    def compare_top(self, a, b, reviewed=20, n_draws=5000, seed=0):
        """Paired bootstrap over the traders of the difference in HFT traders found in the top `reviewed` (b minus a)."""
        observed = self.found_in_top(b, reviewed) - self.found_in_top(a, reviewed)
        rng = np.random.default_rng(seed)
        boot = []
        for _ in range(n_draws):
            rows = rng.integers(0, self.n_traders, self.n_traders)
            boot.append(self.found_in_top(b, reviewed, rows) - self.found_in_top(a, reviewed, rows))
        boot = np.array(boot)
        low, high = np.percentile(boot, [2.5, 97.5])
        p = (1 + np.sum(np.abs(boot - boot.mean()) >= abs(observed))) / (1 + n_draws)
        return {"difference": observed, "low": float(low), "high": float(high), "p": float(p)}

    def calibration(self, result, n_bins=5):
        """Is the trader score a probability? Expected calibration error of the top class, and the HFT score above 0.5."""
        scores, pred = result["scores"], result["pred"]
        confidence = scores.max(axis=2).ravel()
        right = (pred == self.t).ravel()
        edges = np.quantile(confidence, np.linspace(0, 1, n_bins + 1))
        bins = np.clip(np.searchsorted(edges, confidence, side="right") - 1, 0, n_bins - 1)
        ece = sum((bins == k).mean() * abs(confidence[bins == k].mean() - right[bins == k].mean()) for k in range(n_bins))
        hft_score = scores[:, :, self.HFT].ravel()
        is_hft = np.tile(self.t == self.HFT, len(scores))
        high = hft_score >= 0.5
        return {"ECE": float(ece), "HFT score >= 0.5: share HFT": float(is_hft[high].mean()),
                "HFT score >= 0.5: mean score": float(hft_score[high].mean())}

    # ------------------------------------------------------------------ known traders
    def known_traders(self, model, features, rule="mean", weighted=False):
        """Accuracy on traders already seen: train on half of the days, classify the same traders on the other days."""
        d, accuracy = self.data, []
        for s in self.seeds:
            train, test, proba = validation.day_split_proba(model, features, d.y, d.groups, d.days, seed=s, weighted=weighted)
            if rule == "votes":
                pred = rules.amf_thresholds(proba, d.groups[test], d.classes)
            else:
                pred = rules.mean_proba(proba, d.groups[test]).idxmax(axis=1)
            accuracy.append((pred == self.truth.reindex(pred.index)).mean())
        return float(np.mean(accuracy))
