from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score


def wilson_interval(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if total <= 0:
        return (0.0, 0.0)
    p = successes / total
    denominator = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denominator
    radius = z * np.sqrt((p * (1 - p) + z * z / (4 * total)) / total) / denominator
    return float(max(0.0, centre - radius)), float(min(1.0, centre + radius))


def validation_metrics(labels: list[int] | np.ndarray, scores: list[float] | np.ndarray, threshold: float) -> dict[str, Any]:
    y = np.asarray(labels, dtype=int)
    s = np.asarray(scores, dtype=float)
    pred = (s >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    sensitivity = float(tp / (tp + fn)) if tp + fn else 0.0
    specificity = float(tn / (tn + fp)) if tn + fp else 0.0
    result: dict[str, Any] = {
        "sensitivity": sensitivity,
        "specificity": specificity,
        "false_negative_count": int(fn),
        "false_positive_count": int(fp),
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
        "sensitivity_ci95": wilson_interval(int(tp), int(tp + fn)),
        "specificity_ci95": wilson_interval(int(tn), int(tn + fp)),
    }
    if len(np.unique(y)) == 2:
        result["roc_auc"] = float(roc_auc_score(y, s))
        result["pr_auc"] = float(average_precision_score(y, s))
        result["balanced_accuracy"] = (sensitivity + specificity) / 2
    else:
        result["roc_auc"] = None
        result["pr_auc"] = None
        result["balanced_accuracy"] = None
    return result
