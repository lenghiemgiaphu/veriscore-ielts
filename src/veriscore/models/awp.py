r"""Adversarial Weight Perturbation.

.. math::
   \delta = \eta\,\frac{g}{\lVert g\rVert}\lVert w\rVert,\qquad
   w_{adv} = \mathrm{clip}(w + \delta,\; w - \epsilon|w|,\; w + \epsilon|w|)

Step order: backward -> ``scaler.unscale_`` -> ``attack`` -> adversarial forward/backward
(scaled) -> ``restore`` -> ``clip_grad_norm_`` -> ``scaler.step`` -> ``scaler.update``.
Adversarial gradients must be on the same (unscaled) footing as the clean ones: divide the
adversarial loss gradient by the current scale before accumulating, and never call
``unscale_`` twice in one step.
"""

from __future__ import annotations

import torch
from torch import nn


class AWP:
    def __init__(
        self,
        model: nn.Module,
        adv_lr: float = 1e-4,
        adv_eps: float = 1e-2,
        param_filter: str = "weight",
    ) -> None:
        self.model = model
        self.adv_lr = adv_lr
        self.adv_eps = adv_eps
        self.param_filter = param_filter
        self._backup: dict[str, torch.Tensor] = {}

    def attack(self) -> None:
        raise NotImplementedError(
            "TODO(Phase 3): back up once, perturb params with finite grads, clamp to eps box"
        )

    def restore(self) -> None:
        raise NotImplementedError("TODO(Phase 3): restore exactly and clear the backup")
