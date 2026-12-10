"""Evaluate every model on traders never seen, run the checks, and write the numbers and figures of the report.

    python scripts/run_evaluation.py              # about an hour on 2 cores
    HFT_CACHE_DIR=cache python scripts/run_evaluation.py    # keep the fitted predictions: a second run is fast
    HFT_QUICK=1 python scripts/run_evaluation.py  # small forests, 1 split: checks that the code runs

Writes results/results.json (all the numbers, readable), results/facts.json (the numbers as printed
in the report) and the figures in report/figures/.
"""
import json
import os
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

from hft import diagnostics, figures, models
from hft.data import load_training
from hft.evaluation import Experiment
from hft.stats import p_text

QUICK = bool(os.environ.get("HFT_QUICK"))
SEEDS = range(1) if QUICK else range(10)
forest = (lambda: models.amf_forest(n_estimators=10)) if QUICK else models.amf_forest
OUT, FIG = ROOT / "results", ROOT / "report" / "figures"
OUT.mkdir(exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

start = time.perf_counter()
data = load_training(ROOT / "data")
ex = Experiment(data, seeds=SEEDS)
X, X_70 = data.X, data.X_70
print(f"{len(data.y):,} rows, {ex.n_traders} traders, classes {data.classes}", flush=True)

# ---------------------------------------------------------------------------------------- the models
# The benchmark forest is the method of the AMF: trained on the rows as they are. Every other row model
# is trained with trader weights (each trader weighs the same), the final choice of this project.
runs = {
    "forest35": ex.row_runs(forest(), X, name="forest35"),
    "forest70w": ex.row_runs(forest(), X_70, weighted=True, name="forest70w"),
    "v2": ex.row_runs(models.lightgbm(), X, weighted=True, name="v2"),
    "v3": ex.row_runs(models.lightgbm(), X_70, weighted=True, name="v3"),
    "v3u": ex.row_runs(models.lightgbm(), X_70, weighted=False, name="v3u"),
    "xgb": ex.row_runs(models.xgboost(), X_70, weighted=True, name="xgb"),
}
print("row models done", {k: round(v) for k, v in ex.fit_seconds.items()}, flush=True)

results = {
    "majority": ex.majority(),
    "rule": ex.trader_runs({s: models.depth2_rule(data, seed=s) for s in SEEDS}),
    "amf": ex.evaluate(runs["forest35"], "votes"),
    "rfavg": ex.evaluate(runs["forest35"]),
    "rf70": ex.evaluate(runs["forest70w"]),
    "v2": ex.evaluate(runs["v2"]),
    "v3": ex.evaluate(runs["v3"]),
    "v3u": ex.evaluate(runs["v3u"]),
    "xgb": ex.evaluate(runs["xgb"]),
}
NAMES = {
    "majority": "Majority class",
    "rule": "Depth-2 rule on two ratios",
    "amf": "AMF benchmark (forest + thresholds)",
    "rfavg": "Same forest, average of probabilities",
    "rf70": "Forest, 70 features, trader weights, average",
    "v2": "LightGBM, 35 features",
    "v3": "LightGBM, 70 features (final)",
    "v3u": "LightGBM, 70 features, rows as they are",
    "xgb": "XGBoost, 70 features",
}
report = {"models": {}, "comparisons": {}, "checks": {}, "fit_seconds_all_splits": ex.fit_seconds}
facts = {}


def pct(x, d=1):
    return f"{100 * x:.{d}f}"


for key, result in results.items():
    s = ex.summary(result)
    report["models"][key] = {"name": NAMES[key], **s}
    facts.update({f"{key}-acc": pct(s["accuracy"]), f"{key}-low": pct(s["accuracy low"]), f"{key}-high": pct(s["accuracy high"]),
                  f"{key}-bal": pct(s["balanced accuracy"]), f"{key}-hft-recall": pct(s["HFT recall"], 0),
                  f"{key}-hft-found": f"{s['HFT found']:.1f}", f"{key}-auc-hft": f"{s['AUC HFT']:.3f}",
                  f"{key}-brier": f"{s['Brier score']:.3f}", f"{key}-errors": f"{ex.n_traders * (1 - s['accuracy']):.1f}"})

# ---------------------------------------------------------------------------------------- paired comparisons
COMPARISONS = [  # (key, a, b): b against a
    ("rule-majority", "majority", "rule"), ("amf-rule", "rule", "amf"), ("v2-amf", "amf", "v2"),
    ("v3-v2", "v2", "v3"), ("v3-amf", "amf", "v3"), ("rfavg-amf", "amf", "rfavg"),
    ("v3-rf70", "rf70", "v3"), ("v3-v3u", "v3u", "v3"), ("xgb-v3", "v3", "xgb"),
]
for key, a, b in COMPARISONS:
    c = ex.compare(results[a], results[b])
    report["comparisons"][key] = {"a": NAMES[a], "b": NAMES[b], **c}
    facts.update({f"{key}-gain": f"{c['gain (traders)']:+.1f}", f"{key}-interval": f"[{c['gain low']:+.1f}, {c['gain high']:+.1f}]",
                  f"{key}-p-acc": p_text(c["p accuracy"]), f"{key}-p-acc-nb": p_text(c["p accuracy, Nadeau-Bengio"]),
                  f"{key}-bal-points": f"{c['balanced accuracy (points)']:+.1f}", f"{key}-p-bal": p_text(c["p balanced accuracy"])})
    if "p Brier" in c:
        facts.update({f"{key}-p-brier": p_text(c["p Brier"]), f"{key}-p-brier-nb": p_text(c["p Brier, Nadeau-Bengio"])})
    print(f"{key:14s} gain {c['gain (traders)']:+.1f} traders, p = {p_text(c['p accuracy'])}"
          + (f", Brier {c['Brier a']:.3f} -> {c['Brier b']:.3f}, p = {p_text(c['p Brier'])}" if "p Brier" in c else ""), flush=True)

for key, a, b in [("v3-amf", "amf", "v3"), ("v3-v3u", "v3u", "v3")]:
    r = ex.compare_hft_recall(results[a], results[b])
    report["comparisons"][key]["HFT recall"] = r
    facts.update({f"hft-{key}-gain": f"{r['gain (HFT traders)']:+.1f}", f"hft-{key}-interval": f"[{r['low']:+.1f}, {r['high']:+.1f}]",
                  f"hft-{key}-p": p_text(r["p"]), f"hft-{key}-only-a": f"{r['only a finds']:.1f}"})

# ---------------------------------------------------------------------------------------- the final model in detail
v3 = results["v3"]
for i in range(3):
    for j in range(3):
        facts[f"conf-{i}{j}"] = f"{v3['matrix'][i, j]:.1f}"
n_hft = int((ex.t == ex.HFT).sum())
for k in (15, 20, 30):
    facts[f"top{k}-v3"] = f"{ex.found_in_top(v3, k):.1f}"
    facts[f"top{k}-amf"] = f"{ex.found_in_top(results['amf'], k):.1f}"
    facts[f"top{k}-random"] = f"{k * n_hft / ex.n_traders:.1f}"
top = ex.compare_top(results["amf"], v3, 20, n_draws=500 if QUICK else 5000)
facts.update({"top20-v3-amf-diff": f"{top['difference']:+.1f}", "top20-v3-amf-interval": f"[{top['low']:+.1f}, {top['high']:+.1f}]",
              "top20-v3-amf-p": p_text(top["p"]),
              "top20-reviews-random": f"{float(facts['top20-v3']) * ex.n_traders / n_hft:.0f}"})
cal = ex.calibration(v3)
facts.update({"v3-ece": f"{cal['ECE']:.3f}", "v3-hft50-share": pct(cal["HFT score >= 0.5: share HFT"], 0),
              "v3-hft50-score": pct(cal["HFT score >= 0.5: mean score"], 0)})
report["checks"].update({"top": {k: {"final": float(facts[f"top{k}-v3"]), "AMF votes": float(facts[f"top{k}-amf"])} for k in (15, 20, 30)},
                         "top 20, final vs AMF": top, "calibration of the final model": cal})
print("details done", flush=True)

# ---------------------------------------------------------------------------------------- known traders against new traders
known = {"amf": ex.known_traders(forest(), X, "votes"),
         "v3": ex.known_traders(models.lightgbm(), X_70, weighted=True),
         "v3u": ex.known_traders(models.lightgbm(), X_70, weighted=False)}
for key, value in known.items():
    new = report["models"][key]["accuracy"]
    facts.update({f"known-{key}": pct(value), f"premium-{key}": f"{100 * (value - new):.0f}"})
report["checks"]["known traders"] = known
print("known traders", known, flush=True)

# ---------------------------------------------------------------------------------------- fingerprint and importance
finger = diagnostics.fingerprint_test(forest(), X, data.groups, data.y, data.truth, data.days, seeds=range(1 if QUICK else 3))
facts.update({"finger-rows": pct(finger["rows"]), "finger-most-active": pct(finger["most active"]),
              "finger-traders": f"{ex.n_traders * finger['traders']:.0f}", "finger-class": pct(finger["class"]),
              "finger-chance": pct(1 / ex.n_traders)})
families, features = diagnostics.permutation_importance(models.lightgbm(), X_70, data.y, data.groups, data.feature_cols,
                                                        seeds=range(1 if QUICK else 2))
for name, value in families.items():
    facts["imp-" + name.split()[0].lower()] = f"{value:.2f}"
for rank, (name, value) in enumerate(features.head(3).items(), 1):
    facts.update({f"top{rank}-name": name, f"top{rank}-value": f"{value:.2f}"})
report["checks"].update({"fingerprint": finger, "importance by family": families.to_dict(),
                         "importance by feature": features.to_dict()})
print("fingerprint and importance done", flush=True)

# ---------------------------------------------------------------------------------------- figures
classes = data.classes
figures.save(figures.steps(results, {k: NAMES[k] for k in ["majority", "rule", "amf", "v2", "v3"]}, "v3"), FIG / "steps.png")
figures.save(figures.confusion(v3["matrix"], classes), FIG / "confusion.png")
figures.save(figures.roc(results, ex.t, classes, [ex.HFT, ex.MIX, ex.NON],
                         [("amf", figures.MUTED, "AMF benchmark"), ("v3", figures.BLUE, "Final model")]), FIG / "roc.png")
figures.save(figures.known_vs_new([known["amf"], known["v3"]], [report["models"]["amf"]["accuracy"], report["models"]["v3"]["accuracy"]],
                                  ["AMF benchmark", "Final model"]), FIG / "trap.png")
figures.save(figures.fingerprint(finger, ex.n_traders), FIG / "fingerprint.png")
figures.save(figures.importance(families), FIG / "importance.png")

# ---------------------------------------------------------------------------------------- write
suffix = "_quick" if QUICK else ""
json.dump(report, open(OUT / f"results{suffix}.json", "w"), indent=1, default=float)
json.dump(facts, open(OUT / f"facts{suffix}.json", "w"), indent=1)
print(f"written results/results{suffix}.json and results/facts{suffix}.json ({len(facts)} numbers) "
      f"in {(time.perf_counter() - start) / 60:.0f} min")
