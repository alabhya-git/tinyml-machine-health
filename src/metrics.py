"""Classification / anomaly metrics computed from real predictions only."""
from __future__ import annotations

import numpy as np


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray, class_names: list[str],
                           off_name: str = "OFF") -> dict:
    from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

    labels = list(range(len(class_names)))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    prec, rec, f1, sup = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    per_class = {
        name: {"precision": float(prec[i]), "recall": float(rec[i]), "f1": float(f1[i]), "support": int(sup[i])}
        for i, name in enumerate(class_names)
    }
    running = [i for i, n in enumerate(class_names) if n != off_name and sup[i] > 0]
    out = {
        "n": int(len(y_true)),
        "accuracy": float(np.mean(y_true == y_pred)) if len(y_true) else float("nan"),
        "macro_f1": float(np.mean(f1[sup > 0])) if np.any(sup > 0) else float("nan"),
        "running_state_macro_f1": float(np.mean(f1[running])) if running else float("nan"),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "class_names": list(class_names),
    }
    # running-state-only accuracy (exclude windows whose TRUE label is OFF)
    if off_name in class_names:
        off = class_names.index(off_name)
        m = y_true != off
        out["running_state_accuracy"] = float(np.mean(y_true[m] == y_pred[m])) if m.any() else float("nan")
    return out


def anomaly_metrics(scores_known: np.ndarray, scores_anom: np.ndarray, threshold: float) -> dict:
    out = {
        "threshold": float(threshold),
        "known_windows": int(len(scores_known)),
        "anomaly_windows": int(len(scores_anom)),
        "false_positive_rate_known": float(np.mean(scores_known > threshold)) if len(scores_known) else float("nan"),
        "detection_rate_reserved": float(np.mean(scores_anom > threshold)) if len(scores_anom) else float("nan"),
        "known_score_p50": float(np.median(scores_known)) if len(scores_known) else float("nan"),
        "known_score_p99": float(np.percentile(scores_known, 99)) if len(scores_known) else float("nan"),
        "anomaly_score_p50": float(np.median(scores_anom)) if len(scores_anom) else float("nan"),
    }
    if len(scores_known) and len(scores_anom):
        from sklearn.metrics import roc_auc_score

        y = np.r_[np.zeros(len(scores_known)), np.ones(len(scores_anom))]
        out["roc_auc"] = float(roc_auc_score(y, np.r_[scores_known, scores_anom]))
    return out


def format_confusion(cm: list[list[int]], names: list[str]) -> str:
    w = max(8, max(len(n) for n in names) + 1)
    s = "true\\pred".ljust(w) + "".join(n[:w - 1].rjust(w) for n in names) + "\n"
    for i, row in enumerate(cm):
        s += names[i][:w - 1].ljust(w) + "".join(str(v).rjust(w) for v in row) + "\n"
    return s
