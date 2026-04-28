"""Feature extraction for the CONSTRAINT misinformation pipeline.

This module wraps a single TF-IDF vectoriser. The vectoriser is fit on the
training set only; validation and test sets are transformed with the fitted
vectoriser to avoid leakage.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer


@dataclass
class FeaturePipeline:
    """A fitted TF-IDF vectoriser and helper transforms.

    Attributes
    ----------
    vectorizer : TfidfVectorizer
        The scikit-learn vectoriser fitted on the training data.
    """

    vectorizer: TfidfVectorizer

    def transform(self, texts: Iterable[str]) -> csr_matrix:
        return self.vectorizer.transform(list(texts))


def fit_features(train_texts: Iterable[str]) -> FeaturePipeline:
    """Fit a TF-IDF vectoriser on the training texts.

    The vectoriser uses scikit-learn defaults (lowercase=True, sublinear_tf=False,
    no n-grams beyond unigrams), which matches the configuration used in the
    original thesis pipeline.
    """
    vectorizer = TfidfVectorizer()
    vectorizer.fit(list(train_texts))
    return FeaturePipeline(vectorizer=vectorizer)
