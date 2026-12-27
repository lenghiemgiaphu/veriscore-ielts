r"""Task 1 factual grounding against the image description.

.. math::
   P = \frac{|\{e \in E : e \text{ matches some } d \in D\}|}{|E|},\qquad
   R = \frac{|\{d \in D : d \text{ matches some } e \in E\}|}{|D|}

:math:`E` and :math:`D` are the distinct (kind, value) pairs in the essay and description, so
repeating a figure changes nothing. Values match when :math:`|e-d| \le \tau\max(|d|,1)` and kinds
agree. An empty denominator yields ``None``.
This checks number presence, not whether a number is attached to the right entity.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

from veriscore.features.text import normalize_newlines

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

APPROXIMATE_TOLERANCE = 0.05
_APPROXIMATION = re.compile(
    r"\b(?:about|around|approximately|roughly|nearly|almost|some|over|under|close\s+to"
    r"|(?:more|less|fewer)\s+than)\s+$",
    re.IGNORECASE,
)
_TRENDS = {
    "up": re.compile(
        r"\b(?:increas(?:e[sd]?|ing(?:ly)?)|rise[sn]?|rising|rose(?!\s+gardens?)|gr[eo]w(?:s|n|ing|th)?|climb(?:s|ed|ing)?"
        r"|soar(?:s|ed|ing)?|surg(?:e[sd]?|ing)|jump(?:s|ed|ing)?|peak(?:s|ed|ing)?)\b",
        re.IGNORECASE,
    ),
    "down": re.compile(
        r"\b(?:decreas(?:e[sd]?|ing)|declin(?:e[sd]?|ing)|drop(?:s|ped|ping)?|f[ae]ll(?:s|en|ing)?"
        r"|plung(?:e[sd]?|ing)|plummet(?:s|ed|ing)?|reduc(?:e[sd]?|ing|tions?)|dip(?:s|ped|ping)?)\b",
        re.IGNORECASE,
    ),
    "flat": re.compile(
        r"\b(?:stable|stabili[sz]e[sd]?|constant|unchanged|plateau(?:s|ed)?|level(?:s|l?ed)\s+off"
        r"|remain(?:s|ed|ing)?\s+(?:steady|the\s+same))\b",
        re.IGNORECASE,
    ),
    "fluctuate": re.compile(
        r"\b(?:fluctuat(?:e[sd]?|ing|ions?)|volatil(?:e|ity))\b", re.IGNORECASE
    ),
}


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
    missing: list[NumericMention]  # described figures that the essay never uses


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
    """Directions mentioned anywhere in the text. Negation and the subject are ignored."""
    return {direction for direction, pattern in _TRENDS.items() if pattern.search(text)}


def ground(essay: str, image_description: str, tolerance: float = 0.01) -> GroundingResult:
    """Compare essay figures and trends with the description.

    Years match exactly. An approximation before a figure ("about 65%") widens its tolerance to
    ``APPROXIMATE_TOLERANCE``. Trend agreement is the Jaccard overlap of the two direction sets.
    """
    essay = normalize_newlines(essay)
    described = extract_numbers(image_description)
    mentions = []
    used: set[tuple[Kind, float]] = set()
    for mention in extract_numbers(essay):
        approximate = _APPROXIMATION.search(essay[max(0, mention.start - 24) : mention.start])
        allowed = max(tolerance, APPROXIMATE_TOLERANCE) if approximate else tolerance
        matched = [ref for ref in described if is_supported(mention, [ref], allowed)]
        used.update((ref.kind, ref.value) for ref in matched)
        mentions.append((mention, bool(matched)))

    supported: dict[tuple[Kind, float], bool] = {}
    for mention, ok in mentions:
        key = (mention.kind, mention.value)
        supported[key] = supported.get(key, False) or ok
    references = {(ref.kind, ref.value): ref for ref in described}
    trends, expected = extract_trends(essay), extract_trends(image_description)
    return GroundingResult(
        precision=sum(supported.values()) / len(supported) if supported else None,
        recall=len(used) / len(references) if references else None,
        mentions=mentions,
        trend_agreement=len(trends & expected) / len(trends | expected) if expected else None,
        missing=[ref for key, ref in references.items() if key not in used],
    )


FACTUAL_FEATURES: tuple[str, ...] = (
    "fact_has_image_desc", "fact_has_numbers", "fact_precision", "fact_recall", "fact_f1",
    "fact_unsupported_count", "fact_year_coverage", "fact_has_trends", "fact_trend_agreement",
)


def extract_factual_features(essay: str, image_description: str) -> dict[str, float]:
    """Always the same finite columns.

    A ratio that is undefined is 0 and its ``fact_has_*`` flag is 0, so "nothing to check" can be
    told apart from "checked and wrong". Without an image description every value is 0.
    """
    features = dict.fromkeys(FACTUAL_FEATURES, 0.0)
    if not image_description.strip():
        return features
    features["fact_has_image_desc"] = 1.0
    result = ground(essay, image_description)
    if result.recall is not None:
        precision, recall = result.precision or 0.0, result.recall
        features["fact_has_numbers"] = 1.0
        features["fact_precision"] = precision
        features["fact_recall"] = recall
        if precision + recall > 0:
            features["fact_f1"] = 2 * precision * recall / (precision + recall)
        features["fact_unsupported_count"] = float(
            len({(m.kind, m.value) for m, ok in result.mentions if not ok})
        )
        years = {m.value for m in extract_numbers(image_description) if m.kind == "year"}
        if years:
            missing = sum(m.kind == "year" for m in result.missing)
            features["fact_year_coverage"] = 1 - missing / len(years)
    if result.trend_agreement is not None:
        features["fact_has_trends"] = 1.0
        features["fact_trend_agreement"] = result.trend_agreement
    return features
