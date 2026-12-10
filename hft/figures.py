"""The figures of the report. Each function takes numbers already computed and returns a figure."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_curve

from . import stats

BLUE, LIGHT_BLUE, MUTED, INK, GRID = "#2a78d6", "#9ec5f4", "#898781", "#0b0b0b", "#e1e0d9"
CLASS_COLOR = {"HFT": "#2a78d6", "MIX": "#eb6834", "NON HFT": "#1baf7a"}
plt.rcParams.update({"figure.dpi": 100, "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "axes.titlelocation": "left", "grid.color": GRID,
                     "axes.axisbelow": True, "legend.frameon": False})


def save(fig, path):
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def steps(results, names, highlight):
    """Accuracy on traders never seen, with its 95% bootstrap interval, one line per model."""
    keys = list(names)[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 0.55 * len(keys) + 0.9))
    for k, key in enumerate(keys):
        mean, low, high = stats.score_interval(results[key]["correct"])
        colour = BLUE if key == highlight else MUTED
        ax.plot([100 * low, 100 * high], [k, k], color=colour, linewidth=3, solid_capstyle="round")
        ax.scatter([100 * mean], [k], s=90, color=colour, edgecolor="white", linewidth=2, zorder=3)
        ax.text(100 * mean, k + 0.2, f"{100 * mean:.0f}%", ha="center", va="bottom", fontweight="bold")
    ax.set_yticks(range(len(keys)), [names[key] for key in keys])
    ax.set_ylim(-0.6, len(keys) - 0.3)
    ax.set_xlim(40, 100)
    ax.grid(axis="x")
    ax.set_xlabel("Traders never seen, classified correctly (line: 95% interval)")
    return fig


def confusion(matrix, classes):
    fig, ax = plt.subplots(figsize=(3.6, 3.2))
    ax.imshow(matrix, cmap="Blues", vmin=0)
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, f"{matrix[i, j]:.1f}", ha="center", va="center", fontsize=13,
                    color="white" if matrix[i, j] > 20 else INK)
    ax.set_xticks(range(len(classes)), classes)
    ax.set_yticks(range(len(classes)), classes)
    ax.xaxis.set_label_position("top")
    ax.xaxis.tick_top()
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    for side in ax.spines.values():
        side.set_visible(False)
    return fig


def roc(results, t, classes, order, models):
    """One-against-rest ROC curves, mean over the splits. models: [(key, colour, label)]."""
    fig, axes = plt.subplots(1, len(order), figsize=(13, 4.2), sharey=True)
    grid_x = np.linspace(0, 1, 101)
    for ax, k in zip(axes, order):
        ax.plot([0, 1], [0, 1], color=GRID, linewidth=1, linestyle="--")
        for key, colour, label in models:
            scores = results[key]["scores"]
            curves = [np.interp(grid_x, *roc_curve(t == k, s[:, k])[:2]) for s in scores]
            value = np.mean([stats.auc(s[:, k], t == k) for s in scores])
            ax.plot(grid_x, np.mean(curves, axis=0), color=colour, linewidth=2.4, label=f"{label}: AUC {value:.2f}")
        ax.set_title(f"{classes[k]} against the two other classes", fontsize=10)
        ax.set_xlabel("False positive rate")
        ax.grid(True)
        ax.legend(loc="lower right")
    axes[0].set_ylabel("True positive rate")
    fig.tight_layout()
    return fig


def known_vs_new(known, new, labels):
    """Accuracy on traders already seen (other days) and on traders never seen. known, new: lists in the order of labels."""
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    x = np.arange(len(labels))
    for offset, values, colour, name in [(-0.19, known, LIGHT_BLUE, "Traders already seen (other days)"),
                                         (0.19, new, BLUE, "Traders never seen")]:
        bars = ax.bar(x + offset, [100 * v for v in values], 0.36, color=colour, label=name)
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1, f"{bar.get_height():.0f}%",
                    ha="center", fontweight="bold")
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 118)
    ax.set_ylabel("Traders classified correctly (%)")
    ax.legend(loc="upper center", ncol=2)
    return fig


def fingerprint(result, n_traders):
    fig, ax = plt.subplots(figsize=(8, 2.4))
    bars = [("Random forest, from one single row", 100 * result["rows"], BLUE),
            ("Always naming the most active trader", 100 * result["most active"], MUTED),
            (f"Pure chance (1 trader out of {n_traders})", 100 / n_traders, MUTED)][::-1]
    for k, (label, value, colour) in enumerate(bars):
        ax.barh(k, value, color=colour, height=0.6)
        ax.text(value + 1.5, k, f"{value:.0f}%", va="center", fontweight="bold")
    ax.set_yticks(range(len(bars)), [b[0] for b in bars])
    ax.set_xlim(0, 110)
    ax.set_xlabel("Trader named correctly, on days the model has not seen (%)")
    return fig


def importance(concepts):
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.barh(range(len(concepts)), concepts.to_numpy(), color=BLUE, height=0.6)
    for k, value in enumerate(concepts.to_numpy()):
        ax.text(max(value, 0) + 0.004, k, f"{value:+.2f}", va="center")
    ax.set_yticks(range(len(concepts)), concepts.index)
    ax.set_xlim(min(0, concepts.min() * 1.5), concepts.max() * 1.18)
    ax.set_xlabel("Increase of the Brier score when the family is scrambled\n(traders never seen)")
    return fig


def timing(seconds):
    """Time to train each model once on the whole training month. seconds: {label: seconds}, in display order."""
    labels = list(seconds)[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 0.5 * len(labels) + 0.8))
    for k, label in enumerate(labels):
        colour = BLUE if label.startswith("LightGBM") else MUTED
        ax.barh(k, seconds[label], color=colour, height=0.6)
        ax.text(seconds[label] + 0.3, k, f"{seconds[label]:.1f} s", va="center")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlim(0, max(seconds.values()) * 1.15)
    ax.set_xlabel("Seconds to train on the whole training month (2 cores)")
    return fig
