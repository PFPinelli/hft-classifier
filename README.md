# Who are the high-frequency traders?

A classifier of market participants (HFT, MIX, NON HFT) for the French market regulator (AMF), built on
[Challenge Data no. 50](https://challengedata.ens.fr/challenges/50) and **tested on traders it has never seen**.

Pierre-François Pinelli. Project for the course *Introduction to Machine Learning*, MSc in Financial
Engineering, EDHEC Business School, 2026. Full report: [`report/report.pdf`](report/report.pdf).

## The problem, and the trap

Each row of the data is one trader on one stock during one day, with 35 order-book statistics. The class
belongs to the trader, and there are only **86 labelled traders** (105,782 rows).

The rows of a trader are a fingerprint: a random forest trained on some days names the right trader for
90.7% of the rows of other days. So a model can get the class right by *recognising* a trader
instead of learning what makes a trader high-frequency. The challenge platform rewards this, because the test
month contains the same participants with new names. The AMF benchmark classifies 90.1% of the
traders it has already seen, but only 77.2% of new traders.

What the regulator needs is the accuracy on **new** participants. Every choice of this project is made on it.

## Method

- **Evaluation by trader.** 5 folds of traders, stratified by class, repeated 10 times: all the rows of a
  trader are on the same side of every split.
- **Paired tests on the 86 traders.** Sign-flip permutation test (McNemar with one split), the corrected
  resampled t-test of Nadeau and Bengio as a second opinion, bootstrap intervals over the traders. A more
  complex option replaces a simpler one only if it is significantly better; when two options are tied, I keep
  the one that fits the problem best.
- **Features.** The 35 raw features, plus 35 *relative* features: each feature after a signed log, minus its
  mean over the traders on the same stock the same day (a within transformation with stock-by-day fixed
  effects). No imputation: missing values have a meaning (a delay between two venues does not exist for a
  trader on one venue).
- **Model.** LightGBM with default settings, trained with **one weight per trader** ($w_i \propto 1/n_t$), so
  the loss counts each trader once, like the label and the evaluation. The class of a trader is the most
  likely one after averaging the probabilities of its rows (no threshold).

## Results on traders never seen

| Model | Accuracy [95% CI] | Balanced acc. | HFT recall | Brier |
|---|---|---|---|---|
| Majority class | 54.7 [44.2, 65.1] | 33.3 | 0 | |
| Depth-2 rule on two ratios | 67.3 [58.3, 76.0] | 54.7 | 31 | 0.507 |
| AMF benchmark (forest + 85% / 50% vote thresholds) | 77.2 [69.0, 85.1] | 66.8 | 31 | |
| LightGBM, 35 features | 80.6 [72.8, 87.8] | 73.9 | 57 | 0.279 |
| **LightGBM, 70 features, trader weights (final)** | **81.9** [74.4, 88.8] | **75.3** | **58** | **0.274** |

- Final model against the benchmark: +4.0 traders (p = 0.040), balanced accuracy
  +8.5 points (p = 0.021). The two models rank traders almost equally well (AUC of the HFT class
  0.896 and 0.920): the gain comes mostly from the decision rule, which finds new HFT traders that rarely reach the 85% vote threshold.
- Challenge platform (test month, same participants with new names): **0.952** micro-F1 for the final model,
  against 0.929 for the same model without trader weights. Submitted after the model was chosen.
- For the user: reviewing the 20 traders with the highest HFT score finds 11.7 of the 15 HFT traders,
  against 3.5 in random order.
- Relative features (70 against 35 features): +1.1 traders (p = 0.148). Kept for their meaning
  (they remove the effect of the stock and the day), but these data do not show that they help.
- Trader weights against rows as they are: -0.3 traders (p = 0.869). Not separable on
  the score, kept because the model then estimates the class of a trader, not of a row.
- XGBoost against LightGBM: -0.6 traders (p = 0.603). Training once on the whole month
  takes 6.2 s for LightGBM, 6.9 s for XGBoost and 24.2 s for the random forest (2 cores):
  boosting is cheap enough to retrain every month, or per market regime when labels exist.

## Repository

```
hft/                      the package
  data.py                 read the files, relative features
  validation.py           folds by trader, trader weights, out-of-fold probabilities
  rules.py                AMF thresholds, average of probabilities
  stats.py                paired permutation test, Nadeau-Bengio test, bootstrap, AUC
  models.py               LightGBM, the benchmark forest, XGBoost, the depth-2 rule
  evaluation.py           scores on traders never seen, paired comparisons
  diagnostics.py          fingerprint test, permutation importance
  figures.py              figures of the report
scripts/
  explore.py              data figures and the table of the 35 features
  run_evaluation.py       every model and every check (about an hour on 2 cores)
  time_training.py        time to train each model on the whole month
  train_final.py          final model and predictions for the test month
notebooks/
  hft_classifier.ipynb    a walk through the project
results/                  numbers written by the scripts (JSON) and test-month predictions
report/                   report (LaTeX template filled with the numbers of results/, and the PDF)
```

## How to run

1. Download `x_train.csv`, `y_train.csv` and `x_test.csv` from the
   [challenge page](https://challengedata.ens.fr/challenges/50) (free account) and put them in `data/`.
   The data are not redistributed here.
2. Install and run:

```bash
pip install -r requirements.txt
python scripts/explore.py
HFT_CACHE_DIR=cache python scripts/run_evaluation.py   # HFT_QUICK=1 for a 3-minute check
python scripts/time_training.py
python scripts/train_final.py
python report/fill_report.py && cd report && pdflatex report.tex && pdflatex report.tex
```

Every number of the report comes from `results/` and is inserted by `report/fill_report.py`; none is typed by
hand. LightGBM sums in floating point in an order that depends on the number of cores, so a number can differ
in its last digit on another machine.
