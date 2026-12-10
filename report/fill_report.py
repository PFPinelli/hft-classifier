"""Write report.tex from report.tex.in, with the numbers computed by the scripts.

    python report/fill_report.py && cd report && pdflatex report.tex && pdflatex report.tex

A placeholder <<key>> takes the value written by the scripts (results/facts.json, results/timing.json
with the prefix t-, and the comparison of the test-month predictions with the platform submission,
prefix s-). An unknown key stops the script: no number of the report is typed by hand.
"""
import json
import re
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"

values = json.load(open(RESULTS / "facts.json"))

timing = json.load(open(RESULTS / "timing.json"))["median seconds"]
short = {"LightGBM, default settings": "lgbm", "XGBoost, default settings": "xgb", "XGBoost, same trees as LightGBM": "xgb-shape",
         "Random forest of the benchmark": "forest70", "LightGBM, 1 core": "lgbm1", "XGBoost, 1 core": "xgb1",
         "Random forest of the benchmark, 35 features, rows as they are": "forest35"}
for label, key in short.items():
    values[f"t-{key}"] = f"{timing[label]:.1f}"
for key in ("xgb", "xgb-shape", "xgb1", "forest35"):
    base = values["t-lgbm1"] if key == "xgb1" else values["t-lgbm"]
    values[f"t-ratio-{key}"] = f"{float(values[f't-{key}']) / float(base):.2f}"
values["t-ratio-forest70"] = f"{float(values['t-forest70']) / float(values['t-lgbm']):.0f}"

seconds = json.load(open(RESULTS / "results.json"))["fit_seconds_all_splits"]
for key in ("v3", "xgb", "forest70w"):
    values[f"e-{key}"] = f"{seconds[key]:.0f}"

new = pd.read_csv(RESULTS / "submission.csv", index_col=0)["type"]
old = pd.read_csv(RESULTS / "platform_submission_rows_as_they_are.csv", index_col=0)["type"]
values["s-differ"] = str(int((new != old.reindex(new.index)).sum()))
values["s-traders"] = str(len(new))
platform = json.load(open(RESULTS / "platform_scores.json"))
values["s-old"] = f'{platform["LightGBM, 70 features, rows as they are (submitted 2026-11-21)"]:.3f}'
values["s-new"] = f'{platform["LightGBM, 70 features, trader weights, final model (submitted 2026-12-10)"]:.3f}'


def tex(text):
    text = text.replace("< ", "<").replace("<", "$<$\\,")
    return re.sub(r"(^|[\[\s,(])-(?=\d)", r"\1$-$", text).replace("_", r"\_")


def fill(match):
    key = match.group(1)
    if key not in values:
        raise KeyError(f"no value for <<{key}>>")
    return tex(values[key])


source = (HERE / "report.tex.in").read_text()
(HERE / "report.tex").write_text(re.sub(r"<<([^<>]+)>>", fill, source))
print("report.tex written")
