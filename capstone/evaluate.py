"""Metrics for failure class 1, the baseline and the threshold comparison."""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


def majority_class(train_labels):
    """The baseline: always predict the most common class in the training data."""
    return int(pd.Series(train_labels).mode()[0])


def classify(scores, threshold):
    return (np.asarray(scores) >= threshold).astype(int)


def metrics(actual, predicted):
    tn, fp, fn, tp = confusion_matrix(actual, predicted, labels=[0, 1]).ravel()
    return {
        "accuracy": round(float(accuracy_score(actual, predicted)), 4),
        "precision": round(float(precision_score(actual, predicted, zero_division=0)), 4),
        "recall": round(float(recall_score(actual, predicted, zero_division=0)), 4),
        "f1": round(float(f1_score(actual, predicted, zero_division=0)), 4),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
    }


def threshold_table(actual, scores, thresholds=None):
    """Metrics at each candidate threshold. Use validation data only."""
    if thresholds is None:
        thresholds = np.round(np.arange(0.05, 0.96, 0.05), 2)
    rows = [{"threshold": float(t), **metrics(actual, classify(scores, t))} for t in thresholds]
    return pd.DataFrame(rows)


def best_threshold(table, original=0.5):
    """Highest F1 for class 1. A tie goes to the threshold nearest the original."""
    distance = (table["threshold"] - original).abs()
    ranked = table.assign(distance=distance).sort_values(
        ["f1", "distance"], ascending=[False, True], kind="stable"
    )
    return float(ranked.iloc[0]["threshold"])
