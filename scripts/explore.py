"""Exploration of the training month: the two data figures of the report and the table of the 35 features.

    python scripts/explore.py

Writes report/figures/data_missing.png, report/figures/data_features.png and report/features_table.tex.
"""
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy.stats import kruskal

from hft import figures
from hft.data import load_training, signed_log

plt = figures.plt
data = load_training(ROOT / "data")
table, cols, classes = data.table, data.feature_cols, data.classes
truth_name = data.truth.map(lambda k: classes[k])
FIG = ROOT / "report" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

# Missing values and heavy tails
missing = table[cols].isna().mean().sort_values(ascending=False)
shown = missing[missing > 0.005]
otr = table["OTR"].dropna()
fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), gridspec_kw={"width_ratios": [2.2, 1.5, 1.5]})
axes[0].barh(shown.index[::-1], shown.values[::-1], height=0.6, color=figures.BLUE)
axes[0].xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
axes[0].tick_params(axis="y", labelsize=8)
axes[0].set_title(f"Share of missing values ({len(shown)} features of {len(cols)})", fontsize=10)
axes[1].hist(otr.clip(upper=otr.quantile(0.99)), bins=60, color=figures.BLUE)
axes[1].set_title("OTR, capped at its 99th percentile", fontsize=10)
axes[2].hist(signed_log(otr), bins=60, color=figures.BLUE)
axes[2].set_title("OTR, after a log", fontsize=10)
fig.tight_layout()
figures.save(fig, FIG / "data_missing.png")

# Which features separate the classes: Kruskal-Wallis on the median of each trader (to explore, never to select)
logged = signed_log(table[cols])
medians = logged.groupby(table[data.trader_col]).median()
H = pd.Series({f: kruskal(*[medians.loc[truth_name == c, f].dropna() for c in classes]).statistic for f in cols})
H = H.sort_values(ascending=False)
rng = np.random.default_rng(0)
fig, axes = plt.subplots(2, 3, figsize=(10.5, 5.2))
for ax, feature in zip(axes.ravel(), H.index[:6]):
    for k, name in enumerate(classes):
        values = medians.loc[truth_name == name, feature].dropna()
        ax.scatter(k + rng.uniform(-0.2, 0.2, len(values)), values, s=24, color=figures.CLASS_COLOR[name],
                   edgecolor="white", linewidth=0.6)
        ax.plot([k - 0.3, k + 0.3], [values.median()] * 2, color=figures.INK, linewidth=2)
    ax.set_xticks(range(len(classes)), classes)
    ax.set_title(feature, fontsize=10)
    ax.grid(axis="y")
fig.tight_layout()
figures.save(fig, FIG / "data_features.png")

# Table of the 35 features
cell = logged.groupby([table[data.stock_col], table[data.day_col]]).transform("mean").var() / logged.var()
trader = logged.groupby(table[data.trader_col]).transform("mean").var() / logged.var()
lines = [r"\begin{tabular}{lrrrr}", r"\toprule", r"Feature & Missing & $H$ & Stock and day & Trader \\", r"\midrule"]
for f in H.index:
    lines.append(rf"\texttt{{{f.replace('_', chr(92) + '_')}}} & {missing[f]:.0%} & {H[f]:.1f} & {cell[f]:.0%} & {trader[f]:.0%} \\"
                 .replace("%", r"\%"))
lines += [r"\bottomrule", r"\end{tabular}"]
(ROOT / "report" / "features_table.tex").write_text("\n".join(lines) + "\n")

strong = (medians.corr(method="spearman").abs().to_numpy()[np.triu_indices(len(cols), 1)] > 0.8).mean()
print(f"rows {len(table):,}, traders {len(data.truth)}, stocks {table[data.stock_col].nunique()}, days {table[data.day_col].nunique()}")
print(f"OTR: median {otr.median():.1f}, 99th percentile {otr.quantile(0.99):.0f}, max {otr.max():,.0f}")
print(f"best features: {H.head(2).round(1).to_dict()}; pairs with |Spearman| > 0.8: {strong:.0%}")
print(f"variance explained, median feature: trader {trader.median():.0%}, stock and day {cell.median():.0%}")
print("written report/figures/data_missing.png, report/figures/data_features.png, report/features_table.tex")
