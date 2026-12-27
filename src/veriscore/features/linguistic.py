r"""Readability, lexical diversity, cohesion and syntax proxies.

.. math::
   \mathrm{ARI} = 4.71\frac{C}{W} + 0.5\frac{W}{S} - 21.43,\quad
   \mathrm{FKGL} = 0.39\frac{W}{S} + 11.8\frac{Y}{A} - 15.59

.. math::
   \mathrm{CLI} = 0.0588L - 0.296S_{100} - 15.8,\quad
   \mathrm{SMOG} = 1.0430\sqrt{P\cdot 30/\max(S,3)} + 3.1291

:math:`C` letters and digits, :math:`W` words including numbers, :math:`A` alphabetic words,
:math:`S` sentences, :math:`Y` syllables and :math:`P` polysyllables of alphabetic words,
:math:`L` letters per 100 alphabetic words, :math:`S_{100}` sentences per 100 words.
SMOG is extrapolated below 30 sentences instead of being set to zero.
Every function returns finite values for any input; text without words gives zeros.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Iterable, Sequence

import numpy as np

from veriscore.features.legacy import smog_index
from veriscore.features.text import (
    alphabetic,
    content_words,
    count_syllables,
    paragraphs,
    sentences,
    tokens,
)

CONNECTIVES: dict[str, tuple[str, ...]] = {
    "additive": ("moreover", "furthermore", "in addition", "additionally", "also"),
    "contrast": (
        "however", "nevertheless", "on the other hand", "in contrast", "whereas", "although",
    ),
    "causal": ("therefore", "consequently", "because", "as a result", "thus"),
    "sequential": ("firstly", "secondly", "finally", "subsequently", "then"),
    "exemplification": ("for example", "for instance", "such as"),
    "conclusion": ("in conclusion", "overall", "to sum up", "in summary"),
}


def _phrases(items: Iterable[str]) -> re.Pattern[str]:
    options = "|".join(re.escape(item).replace(r"\ ", r"\s+") for item in items)
    return re.compile(rf"\b(?:{options})\b", re.IGNORECASE)


_CONNECTIVES = {name: _phrases(items) for name, items in CONNECTIVES.items()}
_CLOSING = _phrases((*CONNECTIVES["conclusion"], "in general", "to conclude"))
_SUBORDINATORS = _phrases(
    (
        "although", "though", "even though", "because", "since", "while", "whereas", "if",
        "unless", "until", "when", "whenever", "before", "after", "so that", "as long as",
    )
)
_RELATIVE = re.compile(r"\b(?:which|who|whom|whose)\b", re.IGNORECASE)
_PASSIVE = re.compile(
    r"\b(?:is|are|was|were|be|been|being)\s+(?:(?:not|also|then|\w+ly)\s+){0,2}"
    r"(?:\w{2,}ed|made|done|given|taken|seen|shown|known|built|sold|spent|held|kept|found|put|sent"
    r"|written|driven|grown|chosen|thrown|brought|bought|taught|paid|cut|set|led|left|lost|used)\b",
    re.IGNORECASE,
)
_LATINATE = re.compile(r"(?:tion|sion|ment|ity|ance|ence|ism|ive|ous|ate|ify|ize|ise)s?$")


def readability(text: str) -> dict[str, float]:
    all_tokens, n_sentences = tokens(text), len(sentences(text))
    words = alphabetic(all_tokens)
    if not words or not n_sentences:
        return dict.fromkeys(("ari", "fkgl", "cli", "smog", "flesch_ease"), 0.0)
    syllables = [count_syllables(word.lower()) for word in words]
    characters = sum(char.isalnum() for token in all_tokens for char in token)
    letters = sum(char.isalpha() for word in words for char in word)
    sentence_length = len(all_tokens) / n_sentences
    per_word = sum(syllables) / len(words)
    return {
        "ari": 4.71 * characters / len(all_tokens) + 0.5 * sentence_length - 21.43,
        "fkgl": 0.39 * sentence_length + 11.8 * per_word - 15.59,
        "cli": 5.88 * letters / len(words) - 29.6 / sentence_length - 15.8,
        "smog": smog_index(sum(count >= 3 for count in syllables), n_sentences),
        "flesch_ease": 206.835 - 1.015 * sentence_length - 84.6 * per_word,
    }


def mtld(tokens: Sequence[str], threshold: float = 0.72) -> float:
    r"""Mean length of runs whose TTR stays above ``threshold``, averaged over both directions.

    The unfinished last run counts as the partial factor :math:`(1-TTR)/(1-threshold)`. A text
    with no repetition has no factor at all and gets its own length.
    """

    def one_way(sequence: Iterable[str]) -> float:
        factors, seen, length = 0.0, set(), 0
        for token in sequence:
            seen.add(token)
            length += 1
            if len(seen) / length < threshold:
                factors, seen, length = factors + 1, set(), 0
        if length:
            factors += (1 - len(seen) / length) / (1 - threshold)
        return len(tokens) / factors if factors else float(len(tokens))

    if not 0 < threshold < 1:
        raise ValueError("threshold must be in (0, 1)")
    return (one_way(tokens) + one_way(reversed(tokens))) / 2 if len(tokens) else 0.0


def hdd(tokens: Sequence[str], sample_size: int = 42) -> float:
    r""":math:`\sum_t \frac{1}{n}\,[1 - \binom{N-f_t}{n} / \binom{N}{n}]`.

    The expected TTR of a random sample of ``n`` tokens. With fewer than ``n`` tokens the sample
    is the whole text and the value is its plain TTR.
    """
    total = len(tokens)
    if not total:
        return 0.0
    n = min(sample_size, total)
    everything = math.comb(total, n)
    absent = {f: math.comb(total - f, n) / everything for f in set(Counter(tokens).values())}
    return sum(1 - absent[f] for f in Counter(tokens).values()) / n


def _entropy(items: Iterable[object]) -> float:
    counts = np.array(list(Counter(items).values()), dtype=float)
    if not len(counts):
        return 0.0
    shares = counts / counts.sum()
    return float(max(0.0, -(shares * np.log2(shares)).sum()))


def lexical(text: str) -> dict[str, float]:
    words = [word.lower() for word in alphabetic(tokens(text))]
    counts = Counter(words)
    n = max(len(words), 1)
    return {
        "mtld": mtld(words),
        "hdd": hdd(words),
        "hapax_ratio": sum(count == 1 for count in counts.values()) / n,
        "latinate_ratio": sum(len(w) > 5 and bool(_LATINATE.search(w)) for w in words) / n,
        "mean_word_length": sum(map(len, words)) / n,
        "word_length_entropy": _entropy(map(len, words)),
        "punctuation_entropy": _entropy(re.findall(r"[^\w\s]", text)),
    }


def _cosine(a: Counter[str], b: Counter[str]) -> float:
    norm = math.sqrt(sum(v * v for v in a.values()) * sum(v * v for v in b.values()))
    return sum(count * b[word] for word, count in a.items()) / norm if norm else 0.0


def cohesion(text: str) -> dict[str, float]:
    """Connectives per 100 words, similarity of neighbouring sentences and paragraph structure."""
    per_100 = 100 / max(len(tokens(text)), 1)
    counts = {name: len(pattern.findall(text)) for name, pattern in _CONNECTIVES.items()}
    features = {f"connective_{name}": count * per_100 for name, count in counts.items()}
    features["connective_categories"] = float(sum(count > 0 for count in counts.values()))

    bags = [Counter(content_words(sentence)) for sentence in sentences(text)]
    pairs = list(zip(bags, bags[1:], strict=False))
    jaccard = [len(a.keys() & b.keys()) / max(len(a.keys() | b.keys()), 1) for a, b in pairs]
    features["adjacent_jaccard"] = float(np.mean(jaccard)) if pairs else 0.0
    features["adjacent_cosine"] = float(np.mean([_cosine(*p) for p in pairs])) if pairs else 0.0

    parts = paragraphs(text)
    lengths = np.array([len(tokens(part)) for part in parts], dtype=float)
    mean_length = lengths.mean() if len(lengths) else 0.0
    features["paragraph_length_cv"] = float(lengths.std() / mean_length) if mean_length else 0.0
    # Task 1 essays often put the overview second, so any paragraph after the first counts.
    features["has_overview"] = float(any(_CLOSING.match(part) for part in parts[1:]))
    return features


def syntax_proxies(text: str) -> dict[str, float]:
    """Pattern counts per sentence and sentence length spread. No parser is involved."""
    lengths = np.array([len(tokens(sentence)) for sentence in sentences(text)], dtype=float)
    n = max(len(lengths), 1)
    return {
        "subordinator_rate": len(_SUBORDINATORS.findall(text)) / n,
        "relative_rate": len(_RELATIVE.findall(text)) / n,
        "passive_rate": len(_PASSIVE.findall(text)) / n,
        "comma_rate": text.count(",") / n,
        "sentence_length_std": float(lengths.std()) if len(lengths) else 0.0,
        "sentence_length_max_min": float(lengths.max() / lengths.min()) if len(lengths) else 0.0,
    }


def prompt_relevance(essay: str, prompt: str) -> dict[str, float]:
    """Content-word overlap with the prompt. Corpus-fitted scores (BM25) belong inside a fold."""
    essay_words, prompt_words = Counter(content_words(essay)), Counter(content_words(prompt))
    shared = len(essay_words.keys() & prompt_words.keys())
    return {
        "coverage": shared / len(prompt_words) if prompt_words else 0.0,
        "cosine": _cosine(essay_words, prompt_words),
    }


def extract_linguistic_features(essay: str, prompt: str) -> dict[str, float]:
    """All groups under stable names such as ``read_ari`` and ``lex_mtld``."""
    groups = {
        "read": readability(essay),
        "lex": lexical(essay),
        "coh": cohesion(essay),
        "syn": syntax_proxies(essay),
        "prompt": prompt_relevance(essay, prompt),
    }
    return {
        f"{prefix}_{name}": float(value)
        for prefix, features in groups.items()
        for name, value in features.items()
    }
