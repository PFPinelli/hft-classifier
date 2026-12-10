"""Who are the high-frequency traders? A classifier of market participants, judged on traders it has never seen.

Modules
    data        read the challenge files, build the 35 raw and the 35 relative features
    validation  cross-validation by trader, trader weights, out-of-fold probabilities
    rules       from row probabilities to one class per trader (AMF thresholds, average of probabilities)
    stats       paired permutation test, corrected resampled t-test, bootstrap intervals, AUC
    models      the row models (LightGBM, the forest of the AMF benchmark, XGBoost)
    evaluation  scores of a model on traders never seen, and paired comparisons between two models
"""
