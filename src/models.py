"""Classifier definitions for the CONSTRAINT misinformation pipeline.

Seven classical scikit-learn classifiers are constructed, each with a fixed
random seed where applicable so that runs are reproducible. SVC is configured
with `probability=True` so that ROC-AUC can be computed via predicted
probabilities.

The classifier list is the one described in the thesis: Naive Bayes, Random
Forest, AdaBoost, Support Vector Machine, Logistic Regression, Gradient
Boosting, and K-Nearest Neighbours.
"""

from __future__ import annotations

from typing import List, Tuple

from sklearn.base import ClassifierMixin
from sklearn.ensemble import (
    AdaBoostClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

# Single seed used across all randomised classifiers to make runs reproducible.
RANDOM_SEED = 42


def build_models() -> List[Tuple[str, ClassifierMixin]]:
    """Construct the seven classifiers used in the thesis pipeline.

    Returns
    -------
    list of (str, sklearn classifier)
        Each tuple is (display name, fresh untrained classifier instance).
    """
    return [
        ("Naive Bayes", MultinomialNB()),
        ("Random Forest", RandomForestClassifier(random_state=RANDOM_SEED)),
        ("AdaBoost", AdaBoostClassifier(random_state=RANDOM_SEED)),
        ("SVM", SVC(probability=True, random_state=RANDOM_SEED)),
        (
            "Logistic Regression",
            LogisticRegression(max_iter=1000, random_state=RANDOM_SEED),
        ),
        (
            "Gradient Boosting",
            GradientBoostingClassifier(random_state=RANDOM_SEED),
        ),
        ("K-Nearest Neighbours", KNeighborsClassifier()),
    ]
