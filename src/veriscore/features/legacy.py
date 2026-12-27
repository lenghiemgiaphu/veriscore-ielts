r"""baseline_v1 parity features.

With 11 "golden" features :math:`g`: squares :math:`g_i^2` (11), products
:math:`g_i g_j, i<j` (55) and ratios :math:`g_i/(g_j+\epsilon), i \ne j` (110): 176 interactions.

PROPOSED names: the scaffold specification gave the counts but not the lists. See
"Open decisions" in docs/CLAUDE_CODE_HANDOFF.md before claiming parity with any reference.
"""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

BASE_FEATURES: tuple[str, ...] = (
    "char_count", "word_count", "sentence_count", "paragraph_count", "avg_word_length",
    "avg_sentence_length", "sentence_length_std", "unique_word_count", "type_token_ratio",
    "long_word_ratio", "stopword_ratio", "comma_count", "punctuation_ratio", "capital_ratio",
    "digit_count", "connective_count", "syllables_per_word", "complex_word_ratio",
    "flesch_ease", "smog", "prompt_overlap_ratio", "hapax_ratio",
)
GOLDEN_FEATURES: tuple[str, ...] = (
    "word_count", "sentence_count", "paragraph_count", "avg_word_length", "avg_sentence_length",
    "type_token_ratio", "long_word_ratio", "connective_count", "complex_word_ratio",
    "prompt_overlap_ratio", "unique_word_count",
)


def extract_base_features(essay: str, prompt: str) -> dict[str, float]:
    raise NotImplementedError("TODO(Phase 2): exactly BASE_FEATURES, all finite, empty-text safe")


def pairwise_interactions(
    base: pd.DataFrame, golden: Sequence[str] = GOLDEN_FEATURES, eps: float = 1e-6
) -> pd.DataFrame:
    raise NotImplementedError("TODO(Phase 2): 11 squares + 55 products + 110 ratios = 176 columns")
