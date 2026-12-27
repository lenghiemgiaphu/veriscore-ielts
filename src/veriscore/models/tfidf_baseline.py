r"""Diagnostic floor: TF-IDF and BM25 features into Ridge.

.. math::
   \mathrm{bm25}(t,d)=\mathrm{idf}(t)\frac{f_{td}(k_1+1)}{f_{td}+k_1(1-b+b|d|/\overline{|d|})},
   \qquad \mathrm{idf}(t)=\log\left(1+\frac{N-n_t+0.5}{n_t+0.5}\right)

The vocabulary, idf, average length and Ridge coefficients come from the training rows only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, diags
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import Normalizer
from sklearn.utils.validation import check_is_fitted

from veriscore.features.text import tokens


def _words(text: str) -> list[str]:
    return [token.lower() for token in tokens(text)]


class BM25Vectorizer(TransformerMixin, BaseEstimator):
    """Sparse BM25 term weights."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b

    def fit(self, texts: list[str], y: object = None) -> BM25Vectorizer:
        self.vectorizer_ = CountVectorizer(analyzer=_words)
        counts = self.vectorizer_.fit_transform(texts)
        documents = counts.getnnz(axis=0)
        self.idf_ = np.log1p((len(texts) - documents + 0.5) / (documents + 0.5))
        self.average_length_ = float(np.mean([len(_words(text)) for text in texts]))
        return self

    def transform(self, texts: list[str]) -> csr_matrix:
        check_is_fitted(self, "idf_")
        counts = self.vectorizer_.transform(texts).tocsr().astype(float)
        # Unseen words still make a document longer.
        lengths = np.array([len(_words(text)) for text in texts], dtype=float)
        penalty = self.k1 * (1 - self.b + self.b * lengths / self.average_length_)
        per_entry = np.repeat(penalty, np.diff(counts.indptr))
        counts.data = counts.data * (self.k1 + 1) / (counts.data + per_entry)
        return (counts @ diags(self.idf_)).tocsr()


def make_tfidf_ridge(alpha: float = 1.0) -> Pipeline:
    features = FeatureUnion(
        [
            ("word", TfidfVectorizer(analyzer=_words, sublinear_tf=True)),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)),
            # Unit length keeps BM25 on the same scale as the two TF-IDF blocks.
            ("bm25", Pipeline([("weights", BM25Vectorizer()), ("norm", Normalizer())])),
        ]
    )
    return Pipeline([("features", features), ("ridge", Ridge(alpha=alpha))])


def tfidf_ridge_oof(
    frame: pd.DataFrame, folds: pd.DataFrame, seed: int = 42, alpha: float = 1.0
) -> np.ndarray:
    """Out-of-fold overall bands in the order of ``frame``, clipped to [1, 9].

    ``seed`` is accepted for a uniform interface; the default Ridge solver is deterministic.
    """
    if folds["id"].tolist() != frame["id"].astype(str).tolist():
        raise ValueError("folds and frame rows are not aligned")
    essays = frame["essay"].to_numpy(dtype=object)
    y = frame["overall"].to_numpy(dtype=float)
    fold = folds["fold"].to_numpy()
    predictions = np.full(len(frame), np.nan)
    for k in np.unique(fold):
        held_out = fold == k
        model = make_tfidf_ridge(alpha).fit(essays[~held_out].tolist(), y[~held_out])
        predictions[held_out] = model.predict(essays[held_out].tolist())
    return np.clip(predictions, 1.0, 9.0)
