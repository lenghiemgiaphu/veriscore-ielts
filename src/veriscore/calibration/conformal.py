r"""CV+ conformal intervals with local scaling.

With fold model :math:`\hat f_{-k(i)}`, scale :math:`\hat s_{-k(i)}` and residual
:math:`R_i = |y_i - \hat f_{-k(i)}(x_i)| / \hat s_{-k(i)}(x_i)`:

.. math::
   L(x) = q^-_{\alpha}\{\hat f_{-k(i)}(x) - R_i\,\hat s_{-k(i)}(x)\},\quad
   U(x) = q^+_{\alpha}\{\hat f_{-k(i)}(x) + R_i\,\hat s_{-k(i)}(x)\}

where :math:`q^-` is the :math:`\lfloor\alpha(n+1)\rfloor`-th smallest value and :math:`q^+` the
:math:`\lceil(1-\alpha)(n+1)\rceil`-th. Intervals are clipped to [1, 9].

The CV+ worst-case guarantee is about :math:`1-2\alpha` (80% at alpha=0.1), not
:math:`1-\alpha`, and assumes exchangeability. It does not cover Track B prompt shift, and a
stack whose upstream parts saw row i weakens it further. Report empirical coverage.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Intervals:
    lower: np.ndarray
    upper: np.ndarray


class CVPlusConformal:
    def __init__(self, alpha: float = 0.10, locally_adaptive: bool = True) -> None:
        self.alpha = alpha
        self.locally_adaptive = locally_adaptive

    def fit(
        self, oof_predictions: np.ndarray, y: np.ndarray, folds: np.ndarray, oof_scales: np.ndarray
    ) -> CVPlusConformal:
        raise NotImplementedError("TODO(Phase 4): store residuals by fold; floor scales > 0")

    def predict(self, fold_predictions: np.ndarray, fold_scales: np.ndarray) -> Intervals:
        """Inputs have shape (n_test, n_folds)."""
        raise NotImplementedError("TODO(Phase 4): order statistics above; handle small n")
