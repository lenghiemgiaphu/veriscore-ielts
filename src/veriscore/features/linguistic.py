r"""Readability, lexical diversity, cohesion and syntax proxies.

.. math::
   \mathrm{ARI} = 4.71\frac{C}{W} + 0.5\frac{W}{S} - 21.43,\quad
   \mathrm{FKGL} = 0.39\frac{W}{S} + 11.8\frac{Y}{W} - 15.59

.. math::
   \mathrm{CLI} = 0.0588L - 0.296S_{100} - 15.8,\quad
   \mathrm{SMOG} = 1.0430\sqrt{P\cdot 30/S} + 3.1291

:math:`C` letters and digits, :math:`W` words, :math:`S` sentences, :math:`Y` syllables,
:math:`P` polysyllables, :math:`L` and :math:`S_{100}` letters and sentences per 100 words.
SMOG is extrapolated below 30 sentences instead of being set to zero.
"""

from __future__ import annotations

from collections.abc import Sequence

CONNECTIVES: dict[str, tuple[str, ...]] = {
    "additive": ("moreover", "furthermore", "in addition", "also"),
    "contrast": ("however", "nevertheless", "on the other hand", "whereas", "although"),
    "causal": ("therefore", "consequently", "because", "as a result", "thus"),
    "sequential": ("firstly", "secondly", "finally", "subsequently", "then"),
    "exemplification": ("for example", "for instance", "such as"),
    "conclusion": ("in conclusion", "overall", "to sum up"),
}


def readability(text: str) -> dict[str, float]:
    raise NotImplementedError(
        "TODO(Phase 2): ARI, FKGL, CLI, SMOG, Flesch ease; no ratio with a non-positive "
        "denominator; all outputs finite for any input"
    )


def mtld(tokens: Sequence[str], threshold: float = 0.72) -> float:
    r"""Mean length of runs whose TTR stays above ``threshold``, averaged over both directions."""
    raise NotImplementedError("TODO(Phase 2): McCarthy-Jarvis MTLD with partial factor")


def hdd(tokens: Sequence[str], sample_size: int = 42) -> float:
    r""":math:`\sum_t \frac{1}{n}\,[1 - \binom{N-f_t}{n} / \binom{N}{n}]`."""
    raise NotImplementedError("TODO(Phase 2): hypergeometric HD-D; defined fallback if N < n")


def cohesion(text: str) -> dict[str, float]:
    raise NotImplementedError(
        "TODO(Phase 2): per-category connective rates (word-boundary matching) and mean "
        "adjacent-sentence content-word Jaccard"
    )


def syntax_proxies(text: str) -> dict[str, float]:
    raise NotImplementedError("TODO(Phase 2): subordinator, relative-clause and passive rates")


def extract_linguistic_features(essay: str, prompt: str) -> dict[str, float]:
    raise NotImplementedError("TODO(Phase 2): merge all groups under stable prefixed names")
