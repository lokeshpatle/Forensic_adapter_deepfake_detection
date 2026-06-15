import numpy as np
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, precision_score, recall_score, roc_auc_score


def compute_binary_metrics(labels, probs):
    labels = np.asarray(labels).astype(int)
    probs = np.asarray(probs).astype(float)
    preds = (probs >= 0.5).astype(int)

    metrics = {
        "accuracy": float(accuracy_score(labels, preds)),
        "precision": float(precision_score(labels, preds, zero_division=0)),
        "recall": float(recall_score(labels, preds, zero_division=0)),
        "f1": float(f1_score(labels, preds, zero_division=0)),
        "ap": float(average_precision_score(labels, probs)),
    }

    if len(set(labels.tolist())) == 2:
        metrics["auc"] = float(roc_auc_score(labels, probs))
    else:
        metrics["auc"] = 0.0

    return metrics
