"""Evaluation metrics for the CONSTRAINT misinformation pipeline.

Reports accuracy, macro precision, macro recall, macro F1, and ROC-AUC for a
single classifier, plus a full scikit-learn classification report. Macro
averaging is used to report per-class performance evenly, since the CONSTRAINT
splits are roughly balanced but not perfectly so.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Optional

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


@dataclass
class ModelMetrics:
    """Metric summary for one classifier on one evaluation split."""

    name: str
    accuracy: float
    precision_macro: float
    recall_macro: float
    f1_macro: float
    roc_auc: Optional[float]

    def to_row(self) -> dict:
        return asdict(self)


def evaluate_predictions(
    name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: Optional[np.ndarray] = None,
) -> ModelMetrics:
    """Compute headline metrics for a single classifier.

    Parameters
    ----------
    name : str
        Display name of the classifier.
    y_true : np.ndarray
        Integer-encoded ground-truth labels.
    y_pred : np.ndarray
        Integer-encoded predicted labels.
    y_score : np.ndarray, optional
        Predicted scores or probabilities for the positive class. If provided,
        ROC-AUC is computed; otherwise ROC-AUC is reported as None.
    """
    auc: Optional[float] = None
    if y_score is not None:
        try:
            auc = float(roc_auc_score(y_true, y_score))
        except ValueError:
            # ROC-AUC is undefined when only one class is present; report None.
            auc = None
    return ModelMetrics(
        name=name,
        accuracy=float(accuracy_score(y_true, y_pred)),
        precision_macro=float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        recall_macro=float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        f1_macro=float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        roc_auc=auc,
    )


def full_classification_report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    target_names: list[str],
) -> str:
    """Return a full scikit-learn classification report as a string."""
    return classification_report(
        y_true, y_pred, target_names=target_names, zero_division=0
    )
