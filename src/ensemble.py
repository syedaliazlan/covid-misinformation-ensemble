"""Hard-vote ensemble for binary misinformation classification.

The ensemble combines predictions from a list of trained classifiers. For
binary labels encoded as 0/1, summing integer predictions across models and
integer-dividing by the number of models is equivalent to a strict majority
vote: the result is 1 only when at least half of the classifiers voted 1.

This implementation mirrors the approach used in the original thesis. A
`soft_vote` helper is included as well, to support comparisons in future
extensions, but it is not used by the default pipeline.
"""

from __future__ import annotations

from typing import Iterable, List, Tuple

import numpy as np
from sklearn.base import ClassifierMixin
from scipy.sparse import csr_matrix


def hard_vote(
    fitted_models: Iterable[Tuple[str, ClassifierMixin]],
    X: csr_matrix,
) -> np.ndarray:
    """Run each fitted classifier on X and return the majority-vote prediction.

    The result is an integer array of the same length as `X`. For binary labels
    encoded as 0 and 1, the output is `1` where at least half of the classifiers
    predicted 1, and `0` otherwise.
    """
    summed = np.zeros(X.shape[0], dtype=np.int64)
    n = 0
    for _, model in fitted_models:
        summed = summed + model.predict(X)
        n = n + 1
    if n == 0:
        raise ValueError("No models supplied to the ensemble.")
    return summed // n


def soft_vote(
    fitted_models: Iterable[Tuple[str, ClassifierMixin]],
    X: csr_matrix,
) -> np.ndarray:
    """Average predicted class probabilities across classifiers and threshold.

    Each classifier must implement `predict_proba`. The resulting probability
    is the simple mean across classifiers; the predicted label is the argmax.
    Returns an integer array of predicted class indices.
    """
    proba_sum = None
    n = 0
    for _, model in fitted_models:
        if not hasattr(model, "predict_proba"):
            raise ValueError(
                f"Model {type(model).__name__} does not support predict_proba; "
                "soft voting is not available."
            )
        proba = model.predict_proba(X)
        proba_sum = proba if proba_sum is None else proba_sum + proba
        n = n + 1
    if n == 0:
        raise ValueError("No models supplied to the ensemble.")
    proba_mean = proba_sum / n
    return np.argmax(proba_mean, axis=1)
