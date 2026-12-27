r"""Task 1 factual grounding against the image description.

.. math::
   P = \frac{|\{e \in E : e \text{ matches some } d \in D\}|}{|E|},\qquad
   R = \frac{|\{d \in D : d \text{ matches some } e \in E\}|}{|D|}

:math:`E` and :math:`D` are numeric mentions in the essay and description. Values match when
:math:`|e-d| \le \tau\max(|d|,1)` and kinds agree. An empty denominator yields ``None``.
This checks number presence, not whether a number is attached to the right entity.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

Kind = Literal["number", "percentage", "year"]

_UNITS = {
    word: value
    for value, word in enumerate(
        "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
        "fifteen sixteen seventeen eighteen nineteen".split()
    )
}
_TENS = {
    word: value
    for value, word in zip(
        range(20, 100, 10),
        "twenty thirty forty fifty sixty seventy eighty ninety".split(),
        strict=True,
    )
}
_SCALES = {
    "hundred": 1e2, "thousand": 1e3, "million": 1e6, "billion": 1e9, "bn": 1e9, "trillion": 1e12,
}
_SUFFIX = (
    rf"(?:\s*(?P<scale>{'|'.join(_SCALES)})\b)?"
    r"(?P<percent>\s*(?:%|per\s?cent\b|percentage\s+points?\b))?"
)
_DIGITS = re.compile(
    r"(?<!\w)(?<!\d\.)(?P<number>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
    r"(?!\d)(?!(?:st|nd|rd|th)\b)" + _SUFFIX,
    re.IGNORECASE,
)
_WORDS = re.compile(
    rf"\b(?:(?P<tens>{'|'.join(_TENS)})(?:[-\s](?P<ones>{'|'.join(list(_UNITS)[1:10])}))?"
    rf"|(?P<unit>{'|'.join(sorted(_UNITS, key=len, reverse=True))}))\b" + _SUFFIX,
    re.IGNORECASE,
)
_YEAR = re.compile(r"(?:1[89]|20)\d{2}")


@dataclass(frozen=True)
class NumericMention:
    text: str
    value: float
    kind: Kind
    start: int
    end: int


@dataclass(frozen=True)
class GroundingResult:
    precision: float | None
    recall: float | None
    mentions: list[tuple[NumericMention, bool]]
    trend_agreement: float | None


def extract_numbers(text: str) -> list[NumericMention]:
    """Numeric mentions in reading order.

    Covers integers, decimals, thousands separators, percentages, years (1800-2099 written as four
    plain digits), scale words and number words up to ninety-nine. Ordinals are skipped, and so is
    a bare "one", which is usually a pronoun. Compound words such as "two hundred and fifty" are
    read as separate numbers, and fractions such as "half" are not converted.
    """
    mentions: list[NumericMention] = []

    def add(match: re.Match[str], value: float, can_be_year: bool) -> None:
        scale, percent = match["scale"], match["percent"]
        value *= _SCALES[scale.lower()] if scale else 1.0
        if not math.isfinite(value):
            return
        kind: Kind = "percentage" if percent else "number"
        if can_be_year and not scale and not percent:
            kind = "year"
        mentions.append(NumericMention(match[0], value, kind, match.start(), match.end()))

    for match in _DIGITS.finditer(text):
        number = match["number"]
        add(match, float(number.replace(",", "")), bool(_YEAR.fullmatch(number)))
    for match in _WORDS.finditer(text):
        if match["tens"]:
            ones = _UNITS[match["ones"].lower()] if match["ones"] else 0
            value = _TENS[match["tens"].lower()] + ones
        else:
            value = _UNITS[match["unit"].lower()]
            if value == 1 and not match["scale"] and not match["percent"]:
                continue
        add(match, float(value), False)
    return sorted(mentions, key=lambda mention: mention.start)


def is_supported(
    mention: NumericMention, references: Iterable[NumericMention], tolerance: float = 0.01
) -> bool:
    r"""Same kind and :math:`|e-d| \le \tau\max(|d|,1)`; years must match exactly."""
    return any(
        mention.kind == ref.kind
        and abs(mention.value - ref.value)
        <= (0.0 if ref.kind == "year" else tolerance * max(abs(ref.value), 1.0))
        for ref in references
    )


def extract_trends(text: str) -> set[str]:
    raise NotImplementedError("TODO(Phase 2): map verbs/nouns to {up, down, flat, fluctuate}")


def ground(essay: str, image_description: str, tolerance: float = 0.01) -> GroundingResult:
    raise NotImplementedError(
        "TODO(Phase 2): precision, recall, per-mention support flags and trend agreement; "
        "years match exactly; approximations ('about', 'nearly') widen tolerance"
    )
