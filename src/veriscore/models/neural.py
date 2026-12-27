r"""Multi-task ordinal transformer scorer.

Weighted layer pooling over the last :math:`L` layers, :math:`H=\sum_l \mathrm{softmax}(w)_l H_l`,
then attention pooling :math:`\sum_i \alpha_i h_i` concatenated with the masked mean.
Head: 5 targets x 16 thresholds, averaged over multi-sample dropout. Three parameterizations:

- ``cumulative`` and ``corn``: an independent linear unit per threshold.
- ``coral``: :math:`z_k = w^\top h + b_k` with :math:`b_{k+1} = b_k - \mathrm{softplus}(d_k)`, so
  the threshold probabilities are ordered for every input.
"""

from __future__ import annotations

import inspect
import re
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from veriscore.config import NeuralConfig
from veriscore.models.losses import NUM_THRESHOLDS, TARGETS

_LAYER = re.compile(r"(?:^|\.)layers?\.(\d+)\.")


def format_input(prompt: str, image_description: str, essay: str, sep_token: str) -> str:
    """``PROMPT: ... [SEP] IMAGE: ... [SEP] ESSAY: ...`` using the tokenizer's own separator.

    The IMAGE block is left out when there is no description. A separator typed inside a field is
    removed, so a field cannot imitate the boundary of another one.
    """
    parts = [("PROMPT", prompt), ("IMAGE", image_description), ("ESSAY", essay)]
    return f" {sep_token} ".join(
        f"{name}: {text.replace(sep_token, ' ').strip()}"
        for name, text in parts
        if name != "IMAGE" or text.strip()
    )


def encode(
    tokenizer: Any, prompt: str, image_description: str, essay: str, max_length: int
) -> list[int]:
    """Token IDs with special tokens, at most ``max_length`` long.

    The essay is what gets scored, so the context is cut first, from its end. The essay itself is
    cut only if it does not fit on its own.
    """
    if not tokenizer.is_fast:
        raise ValueError("a fast tokenizer is required (character offsets locate the essay)")
    cls, sep = tokenizer.cls_token_id, tokenizer.sep_token_id
    if cls is None or sep is None:
        raise ValueError("the tokenizer needs cls and sep tokens")
    text = format_input(prompt, image_description, essay, tokenizer.sep_token)
    essay_start = text.rindex(f"{tokenizer.sep_token} ESSAY: ") + len(tokenizer.sep_token) + 1
    encoded = tokenizer(
        text, add_special_tokens=False, return_offsets_mapping=True, truncation=False, verbose=False
    )
    ids = encoded["input_ids"]
    boundary = next(
        i for i, (_, end) in enumerate(encoded["offset_mapping"]) if end > essay_start
    )
    context, body = ids[:boundary], ids[boundary:]
    body = body[: max_length - 2]
    room = max_length - 2 - len(body)
    if len(context) > room:
        # Keep the separator that marks where the essay starts, if anything is left before it.
        context = [*context[: room - 1], sep] if room > 1 else []
    return [cls, *context, *body, sep]


def pad_batch(
    sequences: Sequence[Sequence[int]], pad_token_id: int, multiple_of: int = 1
) -> dict[str, Tensor]:
    """Right-pad to the longest sequence (rounded up to ``multiple_of``)."""
    longest = max(len(ids) for ids in sequences)
    longest = -(-longest // multiple_of) * multiple_of
    input_ids = torch.full((len(sequences), longest), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros_like(input_ids)
    for row, ids in enumerate(sequences):
        input_ids[row, : len(ids)] = torch.tensor(ids, dtype=torch.long)
        attention_mask[row, : len(ids)] = 1
    return {"input_ids": input_ids, "attention_mask": attention_mask}


@contextmanager
def _torchscript_optional() -> Iterator[None]:
    """Let transformers 4.x import DeBERTa on torch releases without ``torch.jit.script``.

    transformers decorates five small, pure tensor helpers with it at import time. Compiling them
    is an optimization only, so the plain functions compute the same values. Nothing is patched
    when torch still has the function, and the stand-in is removed after the import.
    """
    if hasattr(torch.jit, "script"):
        yield
        return
    torch.jit.script = lambda function: function
    try:
        yield
    finally:
        del torch.jit.script


def _load_backbone(backbone: str, architecture: Any | None) -> nn.Module:
    """Pretrained weights, or random ones when only the ``architecture`` is wanted."""
    from transformers import AutoConfig, AutoModel

    config = architecture or AutoConfig.from_pretrained(backbone)
    options: dict[str, Any] = {}
    if config.model_type == "modernbert":
        # Compiling for every new sequence length is slower than not compiling, and SDPA avoids
        # depending on whether flash-attn happens to be installed.
        config.reference_compile = False
        options["attn_implementation"] = "sdpa"
    with _torchscript_optional():
        if architecture is None:
            model = AutoModel.from_pretrained(backbone, config=config, **options)
        else:
            model = AutoModel.from_config(config, **options)
    # Some checkpoints are stored in half precision; optimizer states need float32 weights.
    return model.float()


def supports_token_type_ids(backbone: str | Any) -> bool:
    """Whether the backbone has segment embeddings. False for ModernBERT and DeBERTa-v3."""
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(backbone) if isinstance(backbone, str) else backbone
    return config.model_type != "modernbert" and getattr(config, "type_vocab_size", 0) > 0


class AttentionPooling(nn.Module):
    def __init__(self, hidden: int) -> None:
        super().__init__()
        self.score = nn.Sequential(
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Linear(hidden, 1)
        )

    def forward(self, states: Tensor, attention_mask: Tensor) -> Tensor:
        scores = self.score(states).squeeze(-1).float()
        scores = scores.masked_fill(attention_mask == 0, torch.finfo(scores.dtype).min)
        return (scores.softmax(dim=-1).unsqueeze(-1) * states.float()).sum(dim=1)


class CoralHead(nn.Module):
    """One slope per target and thresholds that are ordered by construction."""

    def __init__(self, in_features: int) -> None:
        super().__init__()
        self.slope = nn.Linear(in_features, len(TARGETS), bias=False)
        gap = torch.expm1(torch.tensor(0.5)).log()  # softplus(gap) = 0.5
        self.bias_first = nn.Parameter(torch.full((len(TARGETS), 1), 4.0))
        self.bias_gaps = nn.Parameter(torch.full((len(TARGETS), NUM_THRESHOLDS - 1), gap.item()))

    def forward(self, pooled: Tensor) -> Tensor:
        steps = F.softplus(self.bias_gaps).cumsum(dim=1)
        biases = torch.cat([self.bias_first, self.bias_first - steps], dim=1)
        return self.slope(pooled).float().unsqueeze(-1) + biases


class ThresholdHead(nn.Module):
    """An independent logit for every target and threshold."""

    def __init__(self, in_features: int) -> None:
        super().__init__()
        self.linear = nn.Linear(in_features, len(TARGETS) * NUM_THRESHOLDS)

    def forward(self, pooled: Tensor) -> Tensor:
        return self.linear(pooled).float().unflatten(-1, (len(TARGETS), NUM_THRESHOLDS))


class VeriScoreModel(nn.Module):
    def __init__(self, config: NeuralConfig, backbone_config: Any | None = None) -> None:
        """Load the pretrained ``config.backbone``.

        With ``backbone_config`` the backbone is only built, without weights or downloads, for a
        checkpoint that supplies them.
        """
        super().__init__()
        self.pools = [name for name in config.pooling if name != "weighted_layer"]
        if not self.pools:
            raise ValueError("pooling needs 'attention' or 'masked_mean'")
        self.backbone = _load_backbone(config.backbone, backbone_config)
        settings = self.backbone.config
        self.uses_token_type_ids = (
            supports_token_type_ids(settings)
            and "token_type_ids" in inspect.signature(self.backbone.forward).parameters
        )
        self.n_mixed = 1
        self.layer_weights = None
        if "weighted_layer" in config.pooling:
            self.n_mixed = min(config.last_n_layers, settings.num_hidden_layers)
            self.layer_weights = nn.Parameter(torch.zeros(self.n_mixed))
        hidden = settings.hidden_size
        self.attention = AttentionPooling(hidden) if "attention" in self.pools else None
        self.dropouts = nn.ModuleList(
            nn.Dropout(config.dropout) for _ in range(config.multi_sample_dropout)
        )
        head = CoralHead if config.head == "coral" else ThresholdHead
        self.head = head(hidden * len(self.pools))

    def enable_gradient_checkpointing(self) -> None:
        self.backbone.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )

    def _states(self, inputs: dict[str, Tensor]) -> Tensor:
        if self.layer_weights is None:
            return self.backbone(**inputs).last_hidden_state
        output = self.backbone(**inputs, output_hidden_states=True)
        earlier = output.hidden_states[-self.n_mixed : -1]
        # Pre-norm backbones (ModernBERT) normalize only the last state. Bring the others to the
        # same scale, or the mixture would be dominated by the layer with the largest norm.
        final_norm = getattr(self.backbone, "final_norm", None)
        if final_norm is not None:
            earlier = [final_norm(state) for state in earlier]
        stacked = torch.stack([*earlier, output.last_hidden_state]).float()
        return torch.einsum("l,lbsh->bsh", self.layer_weights.softmax(dim=0), stacked)

    def forward(
        self, input_ids: Tensor, attention_mask: Tensor, token_type_ids: Tensor | None = None
    ) -> Tensor:
        """Return logits of shape (batch, 5, 16)."""
        inputs = {"input_ids": input_ids, "attention_mask": attention_mask}
        if token_type_ids is not None and self.uses_token_type_ids:
            inputs["token_type_ids"] = token_type_ids
        states = self._states(inputs)
        pooled = []
        for name in self.pools:
            if name == "attention":
                pooled.append(self.attention(states, attention_mask))
            else:
                mask = attention_mask.unsqueeze(-1).float()
                pooled.append((states.float() * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1))
        features = torch.cat(pooled, dim=-1)
        # In eval mode dropout is the identity, so one pass is enough.
        dropouts = self.dropouts if self.training else self.dropouts[:1]
        return torch.stack([self.head(dropout(features)) for dropout in dropouts]).mean(dim=0)


def llrd_param_groups(
    model: VeriScoreModel, encoder_lr: float, head_lr: float, weight_decay: float, decay: float
) -> list[dict[str, object]]:
    r"""Layer :math:`l` of :math:`N` gets ``encoder_lr * decay**(N-l)``.

    Embeddings count as layer 0, together with DeBERTa's relative position embeddings, which every
    layer shares. A final norm belongs to the top layer. Everything outside the backbone gets
    ``head_lr``. Biases, norms and other vectors have no weight decay.
    """
    n_layers = model.backbone.config.num_hidden_layers
    groups: dict[tuple[float, float], list[nn.Parameter]] = {}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        lr = head_lr
        if name.startswith("backbone."):
            layer = _LAYER.search(name)
            if layer:
                depth = int(layer[1]) + 1
            else:
                depth = n_layers if "final_norm" in name else 0
            lr = encoder_lr * decay ** (n_layers - depth)
        plain = parameter.ndim < 2 or "bias" in name.rsplit(".", 1)[-1]
        groups.setdefault((lr, 0.0 if plain else weight_decay), []).append(parameter)
    return [
        {"params": parameters, "lr": lr, "weight_decay": wd}
        for (lr, wd), parameters in groups.items()
    ]
