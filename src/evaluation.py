"""Shared classification metrics for validation and future held-out evaluation."""

import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support


def classification_metrics(y_true, y_pred, labels):
    """Calculate aggregate and per-action metrics in the fixed label order.

    Args:
        y_true (array-like): Recorded actions for the evaluated partition.
        y_pred (array-like): Predicted actions in the same row order.
        labels (list[str]): All allowed actions in project configuration order.

    Returns:
        tuple[dict, list[dict]]: Aggregate scores and ordered per-action metrics.
    """
    # Reject invalid inputs instead of silently ignoring unexpected classes.
    true = np.asarray(y_true)
    pred = np.asarray(y_pred)
    if true.ndim != 1 or pred.shape != true.shape or not true.size:
        raise ValueError("Expected nonempty aligned one-dimensional labels")
    if not set(true).union(pred).issubset(labels):
        raise ValueError("Unexpected action in classification metrics")
    if not labels or len(set(labels)) != len(labels):
        raise ValueError("Expected distinct nonempty action labels")

    # Treat each action as positive versus all others (Lecture 07, slide 6).
    precision, recall, f1, support = precision_recall_fscore_support(
        true, pred, labels=labels, average=None, zero_division=0
    )

    # Macro-F1 includes all configured actions; balanced accuracy uses present classes.
    scores = {
        "macro_f1": float(f1.mean()),
        "accuracy": float(accuracy_score(true, pred)),
        "balanced_accuracy": float(recall[support > 0].mean()),
    }
    per_action = [
        {"action": label, "precision": float(p), "recall": float(r),
         "f1": float(f), "support": int(n)}
        for label, p, r, f, n in zip(labels, precision, recall, f1, support)
    ]
    return scores, per_action
