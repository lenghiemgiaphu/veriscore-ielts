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
        if adv_lr <= 0 or adv_eps <= 0:
            raise ValueError("adv_lr and adv_eps must be positive")
        self.model = model
        self.adv_lr = adv_lr
        self.adv_eps = adv_eps
        self.param_filter = param_filter
        self._backup: dict[str, torch.Tensor] = {}

    @torch.no_grad()
    def attack(self) -> None:
        """Perturb every matching parameter that has a finite, non-zero gradient.

        The clean weights are backed up once. A second attack before ``restore`` keeps that backup
        and stays in the box around it.
        """
        for name, param in self.model.named_parameters():
            if not param.requires_grad or param.grad is None or self.param_filter not in name:
                continue
            grad_norm = torch.linalg.vector_norm(param.grad, dtype=torch.float32)
            weight_norm = torch.linalg.vector_norm(param, dtype=torch.float32)
            # A NaN or infinite gradient entry makes the norm non-finite.
            if not torch.isfinite(grad_norm) or grad_norm == 0 or weight_norm == 0:
                continue
            clean = self._backup.get(name)
            if clean is None:
                clean = self._backup[name] = param.detach().clone()
            param.add_(param.grad * (self.adv_lr * weight_norm / grad_norm).to(param.dtype))
            radius = self.adv_eps * clean.abs()
            param.copy_(torch.clamp(param, clean - radius, clean + radius))

    @torch.no_grad()
    def restore(self) -> None:
        """Copy the clean weights back exactly. Does nothing if there was no attack."""
        if not self._backup:
            return
        params = dict(self.model.named_parameters())
        for name, clean in self._backup.items():
            params[name].copy_(clean)
        self._backup.clear()
