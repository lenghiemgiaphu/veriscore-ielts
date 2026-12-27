r"""Feature contributions, token attribution and feedback tips.

Contributions and attributions describe how the *model* reacts to its inputs. They are not causes,
and changing a feature does not promise the matching change in band.

For an additive learner :math:`m` the raw score is :math:`b_m + \sum_j \phi_{mj}(x)`: exact TreeSHAP
values for boosted trees, :math:`w_j (x_j-\mu_j)/\sigma_j` for linear models. With blend weights
:math:`w_m` a fold explains :math:`\sum_m w_m (b_m + \sum_j \phi_{mj})`. Learners without such a
decomposition (multiclass expected band, MLP, transformers) are left out, and
``Contributions.explained_weight`` reports how much of the blend is covered.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import torch
from sklearn.pipeline import Pipeline
from torch import nn

from veriscore.config import ProjectConfig
from veriscore.models.losses import expected_band
from veriscore.models.neural import encode, format_input
from veriscore.models.tabular import ConstantModel, FoldModel, _Stacked, _XGBModel
from veriscore.models.train_neural import Checkpoint

if TYPE_CHECKING:  # the pipeline imports this module
    from veriscore.pipeline import ScoringBundle

MAX_TIPS = 5
_TREE_MODELS = ("xgboost_mae", "xgboost_quantile", "lightgbm_mae", "lightgbm_quantile",
                "catboost_mae")


@dataclass(frozen=True)
class Contributions:
    """``baseline + values.sum(axis=1)`` is the explained part of the blended score, in bands."""

    values: pd.DataFrame  # rows x features
    baseline: np.ndarray  # (N,)
    explained_weight: float  # share of the blend weight that is decomposed, 0 to 1


# --- Tabular -----------------------------------------------------------------------------------


def _additive(
    model: FoldModel, x: np.ndarray, quantile: int | None
) -> tuple[np.ndarray, np.ndarray] | None:
    """(contributions (N, F), baseline (N,)) before clipping to [1, 9]; None if not additive.

    ``quantile`` is the index among the quantiles; None takes the middle one.
    """
    fitted: Any = model.model
    if isinstance(fitted, _Stacked):
        fitted = fitted.models[len(fitted.models) // 2 if quantile is None else quantile]
    if isinstance(fitted, ConstantModel):
        return np.zeros(x.shape), np.full(len(x), fitted.value)
    if isinstance(fitted, Pipeline):
        scaler, linear = fitted[0], fitted[-1]
        return scaler.transform(x) * linear.coef_, np.full(len(x), float(linear.intercept_))
    if model.name not in _TREE_MODELS:
        return None

    if isinstance(fitted, _XGBModel):
        import xgboost as xgb

        table = fitted.booster.predict(xgb.DMatrix(x), pred_contribs=True)
        if table.ndim == 3:  # (N, quantiles, F + 1)
            table = table[:, table.shape[1] // 2 if quantile is None else quantile]
    elif model.name == "catboost_mae":
        from catboost import Pool

        table = fitted.get_feature_importance(Pool(x), type="ShapValues")
    else:
        table = fitted.predict(x, pred_contrib=True)
    table = np.asarray(table, dtype=float)
    return table[:, :-1], table[:, -1]


def tree_shap(model: FoldModel, x: pd.DataFrame) -> pd.DataFrame:
    """Exact TreeSHAP values of one boosted-tree fold model, in bands.

    ``x`` is transformed by the preprocessor of the same fold. Quantile models use the middle
    quantile.
    """
    if model.name not in _TREE_MODELS:
        raise ValueError(f"{model.name} is not a boosted-tree regressor")
    _check_columns(model, x)
    values, _ = _additive(model, x.to_numpy(dtype=float), None)
    return pd.DataFrame(values, index=x.index, columns=x.columns)


def _check_columns(model: FoldModel, x: pd.DataFrame) -> None:
    if list(x.columns) != model.columns:
        raise ValueError("columns differ from the training fold; transform the features first")


def fold_contributions(
    models: dict[str, FoldModel],
    weights: np.ndarray,
    names: list[str],
    x: pd.DataFrame,
    quantiles: Sequence[float] | None = None,
) -> Contributions:
    """Contributions of one fold's stack.

    ``names[m]`` is the blend column that ``weights[m]`` belongs to. Columns without an entry in
    ``models`` (the neural ones) are not decomposed. ``quantiles`` picks the quantile nearest 0.5,
    as the blend does; without it the middle one is used. The sum describes the learners' raw
    output: clipping to [1, 9] and the reordering of crossed quantiles come afterwards.
    """
    if len(names) != len(weights):
        raise ValueError("names and weights have different lengths")
    middle = None if quantiles is None else int(np.argmin(np.abs(np.asarray(quantiles) - 0.5)))
    values, baseline, explained = np.zeros(x.shape), np.zeros(len(x)), 0.0
    table = x.to_numpy(dtype=float)
    for name, weight in zip(names, weights, strict=True):
        if name not in models or weight <= 0:
            continue
        _check_columns(models[name], x)
        parts = _additive(models[name], table, middle)
        if parts is None:
            continue
        values += weight * parts[0]
        baseline += weight * parts[1]
        explained += float(weight)
    total = float(np.sum(weights))
    return Contributions(
        pd.DataFrame(values, index=x.index, columns=x.columns),
        baseline,
        min(explained / total, 1.0) if total > 0 else 0.0,
    )


def explain_bundle(
    bundle: ScoringBundle, frame: pd.DataFrame, neural: dict[str, list[np.ndarray]] | None = None
) -> Contributions:
    """Mean over the fold stacks. A feature that a fold dropped counts as 0 in that fold.

    ``neural`` is the same argument as for ``bundle.score``. Neural scores can appear as features
    of the tabular learners; their direct share of the blend is not decomposed.
    """
    from veriscore.pipeline import feature_table

    neural = neural or {}
    if list(neural) != bundle.neural_runs:
        raise ValueError(f"this bundle needs neural runs {bundle.neural_runs}")
    parts = []
    for position, part in enumerate(bundle.folds):
        bands = {run: folds[position] for run, folds in neural.items()}
        x = part.preprocessor.transform(feature_table(frame, bundle.features, bands))
        # Tabular learners come first in the blend; the remaining weights belong to neural runs.
        rest = len(part.weights) - len(part.models)
        names = [*part.models, *(f"neural:{k}" for k in range(rest))]
        parts.append(fold_contributions(part.models, part.weights, names, x, bundle.quantiles))
    columns = list(dict.fromkeys(name for part in parts for name in part.values.columns))
    aligned = [part.values.reindex(columns=columns, fill_value=0.0).to_numpy() for part in parts]
    return Contributions(
        pd.DataFrame(np.mean(aligned, axis=0), index=frame.index, columns=columns),
        np.mean([part.baseline for part in parts], axis=0),
        float(np.mean([part.explained_weight for part in parts])),
    )


def global_importance(parts: Sequence[Contributions]) -> pd.DataFrame:
    """Mean absolute contribution over all rows of ``parts``, largest first.

    Pass each fold's held-out rows. A feature a fold dropped counts as 0 for that fold's rows.
    """
    n_rows = sum(len(part.values) for part in parts)
    if not n_rows:
        raise ValueError("no rows to summarize")
    totals = pd.concat([part.values.abs().sum() for part in parts]).groupby(level=0).sum() / n_rows
    table = totals.rename_axis("feature").reset_index(name="mean_abs_contribution")
    return table.sort_values(
        ["mean_abs_contribution", "feature"], ascending=[False, True], ignore_index=True
    )


# --- Tokens ------------------------------------------------------------------------------------


def _essay_tokens(
    tokenizer: Any, prompt: str, image: str, essay: str, max_length: int
) -> tuple[list[int], list[tuple[int, int, int]]]:
    """(input IDs, [(position in the input, start, end)]) with character spans in ``essay``."""
    ids = encode(tokenizer, prompt, image, essay, max_length)
    sep = tokenizer.sep_token
    # ``format_input`` replaces separators inside the essay by a space and strips its ends.
    origin, cleaned, i = [], [], 0
    while i < len(essay):
        step = len(sep) if essay.startswith(sep, i) else 1
        origin.append((i, i + step))
        cleaned.append(" " if step > 1 else essay[i])
        i += step
    lead = len("".join(cleaned)) - len("".join(cleaned).lstrip())

    text = format_input(prompt, image, essay, sep)
    marker = f"{sep} ESSAY: "
    label = text.rindex(marker) + len(sep) + 1
    first = text.rindex(marker) + len(marker)
    encoded = tokenizer(
        text, add_special_tokens=False, return_offsets_mapping=True, truncation=False, verbose=False
    )
    offsets = encoded["offset_mapping"]
    boundary = next(i for i, (_, end) in enumerate(offsets) if end > label)
    body = offsets[boundary:][: max_length - 2]
    shift = len(ids) - 1 - len(body)
    if ids[shift:-1] != encoded["input_ids"][boundary:][: max_length - 2]:
        raise RuntimeError("token offsets do not match the encoded input")

    spans = []
    for k, (start, end) in enumerate(body):
        start = max(start, first)
        while start < end and text[start].isspace():  # sentencepiece counts the leading space
            start += 1
        if start < end:
            spans.append(
                (shift + k, origin[lead + start - first][0], origin[lead + end - 1 - first][1])
            )
    return ids, spans


def _integrated_gradients(
    model: nn.Module, ids: list[int], positions: list[int], reference_id: int, head: str,
    steps: int, batch_size: int,
) -> np.ndarray:
    """Attribution of each position, by the midpoint rule on the straight path."""
    device = next(model.parameters()).device
    layer = model.backbone.get_input_embeddings()
    inputs = torch.tensor([ids], device=device)
    with torch.no_grad():
        target = layer(inputs)[0]
        reference = target.clone()
        reference[positions] = layer(torch.tensor([reference_id], device=device))[0]
    difference = target - reference
    total = torch.zeros_like(difference)
    alphas = (torch.arange(steps, device=device, dtype=target.dtype) + 0.5) / steps
    for chunk in alphas.split(max(1, batch_size)):
        path = (reference + chunk[:, None, None] * difference).requires_grad_(True)
        # The model takes IDs, so the embedding layer's output is replaced instead.
        handle = layer.register_forward_hook(lambda *_, path=path: path)
        try:
            repeated = inputs.expand(len(chunk), -1)
            logits = model(repeated, torch.ones_like(repeated))
        finally:
            handle.remove()
        overall = expected_band(logits[:, 0], head)
        total += torch.autograd.grad(overall.sum(), path)[0].sum(dim=0)
    return (total / steps * difference).sum(dim=-1)[positions].cpu().numpy().astype(float)


def token_attributions(
    checkpoint: Path | Checkpoint, row: pd.Series, config: ProjectConfig, steps: int = 16
) -> list[tuple[str, float, int, int]]:
    """Integrated gradients of the overall expected band: (text, score, start, end) per token.

    The baseline is the same input with every essay token replaced by the embedding of ``[MASK]``
    (``[PAD]`` if the tokenizer has no mask token). The prompt, the image description and all
    special tokens stay in place, so the scores add up to the band with the essay minus the band
    with the masked essay, up to the error of ``steps`` integration steps.

    Spans index the essay as given. Essay tokens beyond the model's maximum length are absent.
    A path is loaded on every call; pass a :class:`Checkpoint` to reuse one in memory. Each call
    runs ``steps`` forward and backward passes in fp32, which is slow for a large model on a CPU.
    """
    if steps < 1:
        raise ValueError("steps must be positive")
    if not isinstance(checkpoint, Checkpoint):
        checkpoint = Checkpoint(checkpoint, config.runtime.device, config.runtime.precision)
    model, tokenizer, neural = checkpoint.model, checkpoint.tokenizer, checkpoint.neural
    essay = str(row["essay"])
    ids, spans = _essay_tokens(
        tokenizer, str(row["prompt"]), str(row.get("image_description", "")), essay,
        neural.max_length,
    )
    if not spans:
        return []
    reference = tokenizer.mask_token_id
    if reference is None:
        reference = tokenizer.pad_token_id
    model.requires_grad_(False)
    scores = _integrated_gradients(
        model, ids, [position for position, _, _ in spans], reference, neural.head, steps,
        config.neural.batch_size,
    )
    return [
        (essay[start:end], float(score), start, end)
        for (_, start, end), score in zip(spans, scores, strict=True)
    ]


# --- Tips --------------------------------------------------------------------------------------


def _tip_candidates(f: dict[str, float]) -> list[tuple[str, str]]:
    """(criterion, tip) for every rule that applies. A rule without its feature is skipped."""
    tips: list[tuple[str, str]] = []

    def value(name: str) -> float:
        return float(f.get(name, np.nan))  # comparisons with NaN are False

    words = value("word_count")
    if words < 150 or (words < 250 and not value("fact_has_image_desc") > 0):
        tips.append(("tr", f"The essay has {words:.0f} words. IELTS asks for at least 150 in "
                           "Task 1 and 250 in Task 2."))
    if value("fact_has_numbers") > 0:
        if value("fact_precision") < 0.8:
            tips.append(("tr", f"Only {value('fact_precision'):.0%} of the figures in the essay "
                               "match the image description. Check the others against it."))
        if value("fact_recall") < 0.3:
            tips.append(("tr", f"The essay uses {value('fact_recall'):.0%} of the described "
                               "figures. Consider whether a key figure is missing."))
    if value("prompt_coverage") < 0.3:
        tips.append(("tr", f"The essay uses {value('prompt_coverage'):.0%} of the prompt's key "
                           "words. Check that every part of the question is answered."))

    if value("paragraph_count") < 3:
        tips.append(("cc", f"Paragraph count: {value('paragraph_count'):.0f}. Separate the "
                           "introduction, the main points and the conclusion or overview."))
    if value("coh_connective_categories") <= 2:
        tips.append(("cc", f"Kinds of linking expression found: "
                           f"{value('coh_connective_categories'):.0f} of 6 (such as contrast, "
                           "cause or example). Show how ideas relate where the link is unclear."))

    if value("lex_mtld") < 60:
        tips.append(("lr", f"Vocabulary repeats often (MTLD {value('lex_mtld'):.0f}). Replace "
                           "repeated content words where a precise alternative exists."))
    if value("lex_mean_word_length") < 4.2:
        tips.append(("lr", f"Words are short on average ({value('lex_mean_word_length'):.1f} "
                           "letters). Look for places where a more specific topic word fits."))

    slips = sum(
        float(f.get(name, 0.0))
        for name in ("err_double_space", "err_space_punct", "err_lower_start", "err_repeated")
    )
    if slips > 0:
        tips.append(("gra", f"Mechanical slips found: {slips:.0f} (spacing, repeated words or "
                            "missing capitals). Proofread for them."))
    if value("avg_sent_len") > 30:
        tips.append(("gra", f"Sentences average {value('avg_sent_len'):.0f} words. Split the "
                            "longest ones to keep the grammar under control."))
    if value("syn_subordinator_rate") + value("syn_relative_rate") < 0.3:
        tips.append(("gra", "Few complex sentences were detected. Combine related ideas with "
                            "words such as 'although', 'which' or 'if' where it reads naturally."))
    return tips


def bottleneck_tips(rubric: dict[str, float] | None, features: dict[str, float]) -> list[str]:
    """Up to five writing suggestions, each based on a measured feature.

    The thresholds are rules of thumb, not learned from data, and no band gain is implied. With
    ``rubric`` scores the weakest criterion comes first; without them the criteria take turns.
    """
    grouped: dict[str, list[str]] = {name: [] for name in ("tr", "cc", "lr", "gra")}
    for criterion, tip in _tip_candidates(features):
        grouped[criterion].append(tip)
    if rubric:
        order = sorted(grouped, key=lambda name: rubric.get(name, np.inf))
        ordered = [tip for name in order for tip in grouped[name]]
    else:
        depth = max(map(len, grouped.values()))
        ordered = [tips[i] for i in range(depth) for tips in grouped.values() if i < len(tips)]
    return ordered[:MAX_TIPS]


# --- Calibration -------------------------------------------------------------------------------


def calibration_table(probabilities: np.ndarray, y: np.ndarray, n_bins: int = 10) -> pd.DataFrame:
    """Reliability diagram data with the bins of :func:`threshold_ece`.

    Pairs of (row, threshold) are pooled. Bins without any pair are left out, so
    ``sum(n * |observed - mean_predicted|) / sum(n)`` equals the ECE.
    """
    from veriscore.evaluation.metrics import _THRESHOLDS, threshold_ece

    columns = ["bin_lower", "bin_upper", "mean_predicted", "observed", "n"]
    if threshold_ece(probabilities, y, n_bins) is None:  # also validates the input
        return pd.DataFrame(columns=columns)
    probabilities, y = np.asarray(probabilities, dtype=float), np.asarray(y, dtype=float)
    usable = np.isfinite(probabilities).all(axis=1) & np.isfinite(y)
    confidence = probabilities[usable].ravel()
    outcome = (y[usable, None] > _THRESHOLDS).astype(float).ravel()
    bins = np.minimum((confidence * n_bins).astype(int), n_bins - 1)
    count = np.bincount(bins, minlength=n_bins)
    seen = np.flatnonzero(count)
    return pd.DataFrame(
        {
            "bin_lower": seen / n_bins,
            "bin_upper": (seen + 1) / n_bins,
            "mean_predicted": np.bincount(bins, confidence, n_bins)[seen] / count[seen],
            "observed": np.bincount(bins, outcome, n_bins)[seen] / count[seen],
            "n": count[seen],
        },
        columns=columns,
    )
