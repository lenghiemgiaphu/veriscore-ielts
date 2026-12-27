r"""Multi-task ordinal transformer scorer.

Weighted layer pooling over the last :math:`L` layers, :math:`H=\sum_l \mathrm{softmax}(w)_l H_l`,
then attention pooling :math:`\sum_i \alpha_i h_i` concatenated with the masked mean.
Head: 5 targets x 16 thresholds, averaged over multi-sample dropout.
"""

from __future__ import annotations

from torch import Tensor, nn

from veriscore.config import NeuralConfig


def format_input(prompt: str, image_description: str, essay: str, sep_token: str) -> str:
    """``PROMPT: ... [SEP] IMAGE: ... [SEP] ESSAY: ...`` using the tokenizer's own separator."""
    raise NotImplementedError("TODO(Phase 3): essay text must survive truncation of long context")


def supports_token_type_ids(backbone: str) -> bool:
    raise NotImplementedError("TODO(Phase 3): False for ModernBERT; decide from model config")


class VeriScoreModel(nn.Module):
    def __init__(self, config: NeuralConfig) -> None:
        super().__init__()
        raise NotImplementedError("TODO(Phase 3): AutoModel backbone, pooling, dropouts, head")

    def forward(
        self, input_ids: Tensor, attention_mask: Tensor, token_type_ids: Tensor | None = None
    ) -> Tensor:
        """Return logits of shape (batch, 5, 16)."""
        raise NotImplementedError("TODO(Phase 3): omit token_type_ids when unsupported")


def llrd_param_groups(
    model: VeriScoreModel, encoder_lr: float, head_lr: float, weight_decay: float, decay: float
) -> list[dict[str, object]]:
    r"""Layer :math:`l` of :math:`N` gets ``encoder_lr * decay**(N-l)``."""
    raise NotImplementedError("TODO(Phase 3): every trainable param in exactly one group")
