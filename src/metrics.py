import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


# Metrics of the toxic class; the two AUCs only when the probabilities are given
def compute_metrics(y_true, y_pred, y_score=None) -> dict[str, float]:
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred),
        "recall": recall_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
    }
    if y_score is not None:
        metrics["roc_auc"] = roc_auc_score(y_true, y_score)
        metrics["pr_auc"] = average_precision_score(y_true, y_score)
    return metrics


# Share of the comments that are not toxic but were predicted toxic
def false_positive_rate(y_true, y_pred) -> float:
    return float(np.asarray(y_pred)[np.asarray(y_true) == 0].mean())
