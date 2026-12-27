r"""baseline_v1 features: 22 per-essay features and 176 interactions.

With 11 "golden" features :math:`g`: squares :math:`g_i^2` (11), products
:math:`g_i g_j, i<j` (55) and ratios :math:`g_i/(g_j+\epsilon), i \ne j` (110).

The guarded variant used outside baseline_v1 keeps the same columns but replaces squares and
products by :math:`\mathrm{sign}(x)\log(1+|x|)` and ratios by :math:`g_i/(|g_j|+1)`, because
Flesch ease can be zero or negative and makes the raw ratios explode.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from itertools import combinations, permutations
from typing import Literal

import numpy as np
import pandas as pd

from veriscore.features.text import (
    alphabetic,
    count_syllables,
    normalize_newlines,
    paragraphs,
    sentences,
    tokens,
)

BASE_FEATURES: tuple[str, ...] = (
    "char_count", "word_count", "sentence_count", "paragraph_count",
    "question_marks", "exclamation_marks", "semicolons", "quotes",
    "flesch_ease", "gunning_fog", "smog", "avg_sent_len", "n_complex",
    "unique_words", "ttr", "long_word_ratio",
    "err_double_space", "err_space_punct", "err_lower_start", "err_repeated",
    "prompt_overlap_count", "prompt_overlap_ratio",
)
NEURAL_FEATURE = "deberta_pred"
GOLDEN_FEATURES: tuple[str, ...] = (
    NEURAL_FEATURE, "word_count", "sentence_count", "paragraph_count", "avg_sent_len",
    "unique_words", "n_complex", "ttr", "flesch_ease", "gunning_fog", "smog",
)
_REPEATED = re.compile(r"\b(?!(?:had|that)\b)([^\W\d_]+)\s+\1\b", re.IGNORECASE)


def smog_index(polysyllables: int, sentence_count: int) -> float:
    r""":math:`1.0430\sqrt{P \cdot 30 / \max(S, 3)} + 3.1291`.

    Defined for texts under 30 sentences, where a common implementation returns 0. The floor of
    three sentences stops one long sentence from dominating the extrapolation.
    """
    return 1.0430 * float(np.sqrt(polysyllables * 30 / max(sentence_count, 3))) + 3.1291


def extract_base_features(essay: str, prompt: str) -> dict[str, float]:
    """Exactly ``BASE_FEATURES``, all finite. Text without any word gives 0 for every ratio.

    Word counts include numbers, as in the IELTS word limit. Syllable-based terms use alphabetic
    words only.
    """
    essay = normalize_newlines(essay)
    all_tokens = [token.lower() for token in tokens(essay)]
    words = alphabetic(all_tokens)
    parts = sentences(essay)
    n_tokens, n_sentences = len(all_tokens), len(parts)
    syllables = [count_syllables(word) for word in words]
    n_complex = sum(count >= 3 for count in syllables)
    unique = set(all_tokens)
    prompt_words = set(tokens(prompt.lower()))
    overlap = len(unique & prompt_words)
    sentence_length = n_tokens / n_sentences if n_sentences else 0.0

    features = {
        "char_count": len(essay),
        "word_count": n_tokens,
        "sentence_count": n_sentences,
        "paragraph_count": len(paragraphs(essay)),
        "question_marks": essay.count("?"),
        "exclamation_marks": essay.count("!"),
        "semicolons": essay.count(";"),
        "quotes": len(re.findall(r"[\"\u201c\u201d]", essay)),
        "flesch_ease": 0.0,
        "gunning_fog": 0.0,
        "smog": smog_index(n_complex, n_sentences) if words else 0.0,
        "avg_sent_len": sentence_length,
        "n_complex": n_complex,
        "unique_words": len(unique),
        "ttr": len(unique) / n_tokens if n_tokens else 0.0,
        "long_word_ratio": sum(len(w) > 6 for w in words) / n_tokens if n_tokens else 0.0,
        "err_double_space": len(re.findall(r"(?<=\S)[ \t]{2,}(?=\S)", essay)),
        "err_space_punct": len(re.findall(r"(?<=\S)[ \t]+[,.;:!?](?!\w)", essay)),
        "err_lower_start": sum(tokens(part)[0][0].islower() for part in parts),
        "err_repeated": len(_REPEATED.findall(essay)),
        "prompt_overlap_count": overlap,
        "prompt_overlap_ratio": overlap / len(prompt_words) if prompt_words else 0.0,
    }
    if words:
        features["flesch_ease"] = (
            206.835 - 1.015 * sentence_length - 84.6 * sum(syllables) / len(words)
        )
        features["gunning_fog"] = 0.4 * (sentence_length + 100 * n_complex / len(words))
    return {name: float(features[name]) for name in BASE_FEATURES}


def _signed_log1p(values: np.ndarray) -> np.ndarray:
    return np.sign(values) * np.log1p(np.abs(values))


def pairwise_interactions(
    base: pd.DataFrame,
    golden: Sequence[str] = GOLDEN_FEATURES,
    eps: float = 1e-6,
    mode: Literal["legacy", "guarded"] = "legacy",
) -> pd.DataFrame:
    """Squares, products and both ratio directions: 176 columns for 11 golden features.

    ``deberta_pred`` may be absent when the neural model is disabled. Its 31 interactions are then
    left out (145 columns) instead of being filled with a made-up prediction. Any other missing
    golden feature is an error.
    """
    if mode not in ("legacy", "guarded"):
        raise ValueError(f"unknown interaction mode: {mode!r}")
    names = [name for name in golden if name in base or name != NEURAL_FEATURE]
    absent = [name for name in names if name not in base]
    if absent:
        raise ValueError(f"missing golden feature(s): {absent}")
    values = {name: base[name].to_numpy(dtype=float) for name in names}
    guarded = mode == "guarded"

    def ratio(top: np.ndarray, bottom: np.ndarray) -> np.ndarray:
        if guarded:
            return top / (np.abs(bottom) + 1.0)
        shifted = bottom + eps
        return top / np.where(shifted == 0, eps, shifted)

    columns: dict[str, np.ndarray] = {}
    for name in names:
        square = values[name] ** 2
        columns[f"{name}__sq"] = _signed_log1p(square) if guarded else square
    for a, b in combinations(names, 2):
        product = values[a] * values[b]
        columns[f"{a}__x__{b}"] = _signed_log1p(product) if guarded else product
    for a, b in permutations(names, 2):
        columns[f"{a}__div__{b}"] = ratio(values[a], values[b])
    return pd.DataFrame(columns, index=base.index)
