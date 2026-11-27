"""
Evaluation metrics for Stage 1 token-level error detection (Precision, Recall, F1, F0.5, F2).
"""

from dataclasses import dataclass
from typing import Sequence
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
)


@dataclass(frozen=True)
class DetectionMetrics:
    """Immutable container for binary token error detection metrics."""

    precision: float
    recall: float
    f1: float
    f05: float
    accuracy: float
    support_pos: int
    support_total: int
    f2: float = 0.0
    fbeta: float = 0.0
    beta: float = 2.0

    def summary_row(self, model_name: str) -> str:
        """Format metrics as a single Markdown table row."""
        score = self.fbeta if self.fbeta > 0.0 or self.beta != 0.5 else self.f05
        return (
            f"| {model_name:<36} | "
            f"{self.precision * 100:>6.2f}% | "
            f"{self.recall * 100:>6.2f}% | "
            f"{self.f1 * 100:>6.2f}% | "
            f"{score * 100:>6.2f}% | "
            f"{self.support_pos:>6d} / {self.support_total:<6d} |"
        )


def compute_detection_metrics(
    y_true: Sequence[int | bool] | np.ndarray,
    y_pred: Sequence[int | bool] | np.ndarray,
    beta: float = 2.0,
) -> DetectionMetrics:
    """Compute Precision, Recall, F1, F0.5, F2, F_beta, and Accuracy."""
    y_t = np.asarray(y_true, dtype=int)
    y_p = np.asarray(y_pred, dtype=int)

    if len(y_t) != len(y_p):
        raise ValueError(f"Length mismatch: y_true ({len(y_t)}) != y_pred ({len(y_p)})")

    support_pos = int(np.sum(y_t == 1))
    support_total = len(y_t)

    prec = float(precision_score(y_t, y_p, zero_division=0.0))
    rec = float(recall_score(y_t, y_p, zero_division=0.0))
    f1 = float(f1_score(y_t, y_p, zero_division=0.0))
    f05 = float(fbeta_score(y_t, y_p, beta=0.5, zero_division=0.0))
    f2 = float(fbeta_score(y_t, y_p, beta=2.0, zero_division=0.0))
    fbeta = float(fbeta_score(y_t, y_p, beta=beta, zero_division=0.0))
    acc = float(accuracy_score(y_t, y_p))

    return DetectionMetrics(
        precision=prec,
        recall=rec,
        f1=f1,
        f05=f05,
        accuracy=acc,
        support_pos=support_pos,
        support_total=support_total,
        f2=f2,
        fbeta=fbeta,
        beta=float(beta),
    )


def find_optimal_threshold(
    y_true: np.ndarray,
    y_probs: np.ndarray,
    beta: float = 2.0,
    num_thresholds: int = 181,
) -> tuple[float, DetectionMetrics]:
    """Find probability threshold maximizing F_beta (default F_2)."""
    thresholds = np.linspace(0.05, 0.95, num_thresholds)
    best_thresh = 0.5
    best_metrics = compute_detection_metrics(y_true, y_probs >= 0.5, beta=beta)
    best_score = best_metrics.fbeta

    for th in thresholds:
        preds = (y_probs >= th).astype(int)
        metrics = compute_detection_metrics(y_true, preds, beta=beta)
        if metrics.fbeta > best_score:
            best_score = metrics.fbeta
            best_thresh = float(th)
            best_metrics = metrics

    return best_thresh, best_metrics
