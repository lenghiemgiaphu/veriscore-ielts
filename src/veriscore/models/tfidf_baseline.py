r"""Diagnostic floor: TF-IDF and BM25 features into Ridge.

.. math::
   \mathrm{bm25}(t,d)=\mathrm{idf}(t)\frac{f_{td}(k_1+1)}{f_{td}+k_1(1-b+b|d|/\overline{|d|})}
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def tfidf_ridge_oof(frame: pd.DataFrame, folds: pd.DataFrame, seed: int = 42) -> np.ndarray:
    raise NotImplementedError(
        "TODO(Phase 3): fit vocabulary, idf, average length and Ridge on training folds only"
    )
