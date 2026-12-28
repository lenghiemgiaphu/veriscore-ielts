"""Tokenization shared by every feature group, so that all of them count the same units.

Syllables use a rule-based counter rather than an optional pronunciation dictionary. A dictionary
that is installed on the training machine but not on the serving machine would silently change
feature values between the two.
"""

from __future__ import annotations

import re
import unicodedata
from functools import lru_cache

_NUMBER = r"\d+(?:[.,]\d+)*[^\W\d_]*"
_WORD = r"[^\W\d_]+(?:['\u2019-][^\W\d_]+)*"
_TOKEN = re.compile(rf"{_NUMBER}|{_WORD}")

# Abbreviations that never end a sentence; "etc." may, if a capital letter follows.
_ABBREVIATIONS = re.compile(
    r"(?:\b(?:e\.g|i\.e|mr|mrs|ms|dr|prof|st|vs|approx|fig)|\b(?!I\b)[A-Za-z])\.$", re.IGNORECASE
)
_LONGEST_ABBREVIATION = len("approx.")
_BOUNDARY = re.compile(
    r"(?<![.!?])[.!?]+[\"'\u201d\u2019)\]]*(?=\s+)"  # normal end of sentence
    r"|(?<=[a-z])[.!?](?=[A-Z])"  # missing space: "in 1990.The"
)
_NOT_SPACE = re.compile(r"\S")

STOPWORDS = frozenset(
    """a about above after again against all also am an and any are as at be because been before
    being below between both but by can could did do does doing down during each few for from
    further had has have having he her here hers him his how i if in into is it its itself just may
    me might more most must my no nor not now of off on once one only or other our out over own per
    same shall she should so some such than that the their them then there these they this those
    through to too under until up us very was we were what when where which while who whom whose
    why will with would you your""".split()
)


def normalize_newlines(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def paragraphs(text: str) -> list[str]:
    """Non-blank lines. The data separates paragraphs with single or double newlines."""
    return [line.strip() for line in normalize_newlines(text).split("\n") if line.strip()]


def sentences(text: str) -> list[str]:
    """Rule-based splitter. A line break always ends a sentence.

    Sentences may start in lower case, because learners make that mistake and it is a feature.
    Each boundary looks at the few characters around it only, so the time stays linear.
    """
    found = []
    for paragraph in paragraphs(text):
        start = 0
        for match in _BOUNDARY.finditer(paragraph):
            end = match.end()
            if match[0] == "." and _ABBREVIATIONS.search(
                paragraph, max(start, end - _LONGEST_ABBREVIATION), end
            ):
                continue
            following = _NOT_SPACE.search(paragraph, end)
            # "etc. and" and "(books, etc.) remained" continue the same sentence.
            closes_bracket = match[0][-1] in ")]"
            etc = paragraph[max(start, end - 4) : end].lower() == "etc."
            if following and following[0].islower() and (closes_bracket or etc):
                continue
            found.append(paragraph[start:end].strip())
            start = end
        found.append(paragraph[start:].strip())
    return [sentence for sentence in found if _TOKEN.search(sentence)]


def tokens(text: str) -> list[str]:
    """Words and numbers. "1,250", "don't" and "well-known" are one token each."""
    return _TOKEN.findall(text)


def alphabetic(token_list: list[str]) -> list[str]:
    return [token for token in token_list if not token[0].isdigit()]


def content_words(text: str) -> list[str]:
    """Lower-cased words without stopwords and numbers."""
    words = (word.lower().replace("\u2019", "'") for word in alphabetic(tokens(text)))
    return [word for word in words if word not in STOPWORDS and len(word) > 1]


_EXCEPTIONS = {
    "argue": 2, "argues": 2, "business": 2, "businesses": 3, "evening": 2, "every": 2,
    "everyone": 3, "everything": 3, "everywhere": 3, "homework": 2, "household": 2,
    "households": 2, "lifestyle": 2, "lifestyles": 2, "lifetime": 2, "likewise": 2,
    "moreover": 3, "nevertheless": 4, "recipe": 3, "recipes": 3,
    "safety": 2, "someone": 2, "something": 2, "sometimes": 2, "somewhere": 2,
    "therefore": 2, "vegetable": 4, "vegetables": 4, "wednesday": 2,
}
# Two adjacent vowel letters that are pronounced separately.
_HIATUS = re.compile(
    r"(?<![ctgs])ia(?!ge)|(?<![ctgxl])iou(?!r)|(?<![qg])uen|io$|iod|iol|(?<=[tdn])ua(?!r[dt]\b)|(?<=s)ual"
    r"|(?<![ct])ien|scien|iet|(?<=[a-z]{2})ier\b|iest\b|(?<=[a-z]{2})iu|[ae]ums?\b|eo(?![pu])"
    r"|creat|\barea|\bidea|\breali|[aeou]ing\b|(?<=[^aeiou])ying\b|(?<=[aeiou])y(?=[aeiou])(?!ed?\b)"
    r"(?!es\b)|poe|sm\b|thm\b"
)


def _count_simple(word: str) -> int:
    if word in _EXCEPTIONS:
        return _EXCEPTIONS[word]
    count = len(re.findall(r"[aeiouy]+", word))
    if count > 1 and (
        re.search(r"[^aeiouyl]e$|[aeiouy]le$|[gq]ues?$|[aeiouy]les$", word)
        or re.search(r"[^aeiouylsxzcg]es$", word) and not word.endswith(("ches", "shes"))
        or re.search(r"[^aeiouytdlr]ed$|[aeiouyl]led$|[aeiouyr]red$", word)
    ):
        count -= 1
    if re.search(r"[aeiouy][^aeiouy]*[^aeiouy]e(?:ly|less|ful|ness)$", word):
        count -= 1
    elif re.search(r"[aeiouy].*[^aeiouyl]ements?$", word):
        count -= 1
    count += len(_HIATUS.findall(word))
    return max(count, 1)


@lru_cache(maxsize=65536)
def count_syllables(word: str) -> int:
    """Syllables in an English word, at least 1. A token that starts with a digit counts as 1."""
    if not word or word[0].isdigit():
        return 1
    total = 0
    for part in word.lower().replace("\u2019", "'").split("-"):
        base, _, suffix = part.partition("'")
        final_accent = base.endswith("\u00e9")
        base = "".join(
            c for c in unicodedata.normalize("NFD", base) if not unicodedata.combining(c)
        )
        if not base:
            continue
        if suffix == "t" and base.endswith("n") and len(base) > 1:  # did-n't, but do-n't
            base = base[:-1]
            total += base[-1] not in "aeiou"
        elif suffix in ("ll", "ve", "d"):
            total += base[-1] not in "aeiouy"
        total += _count_simple(base) + (final_accent and base[-2:-1] not in "aeiou")
        # "cafe" loses its final e to the silent-e rule, which the accent then restores.
    return max(total, 1)
