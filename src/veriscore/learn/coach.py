"""Rule-based writing feedback shown next to the score.

Nothing here is a grade. Every rule is a surface pattern, so each one is written to stay silent
when it cannot be sure: a wrong correction costs a learner more than a missed one. Rules that only
guess ("no clear opinion found") say so in their text.

**Spans.** Marks index the essay exactly as it was sent, ``\\r\\n`` included, and count Unicode
code points as Python does. A JavaScript client counts UTF-16 units and must convert, otherwise
marks after an emoji are shifted.

The rules read the text with newlines normalised; positions are mapped back at the end. All
patterns take linear time, because the essay may be 20,000 characters of anything.
"""

from __future__ import annotations

import re
from bisect import bisect_left
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from functools import cached_property
from itertools import combinations

from veriscore.api.schemas import FactualReport, PredictRequest, TaskType
from veriscore.api.service import _MIN_STOPWORD_SHARE, MIN_WORDS, ScoringService, _newline_offsets
from veriscore.features.factual import (
    _APPROXIMATION,
    APPROXIMATE_TOLERANCE,
    extract_numbers,
)
from veriscore.features.linguistic import (
    _CLOSING,
    _CONNECTIVES,
    _RELATIVE,
    _SUBORDINATORS,
    CONNECTIVES,
    _phrases,
)
from veriscore.features.text import (
    _TOKEN,
    STOPWORDS,
    normalize_newlines,
    paragraphs,
    sentences,
    tokens,
)
from veriscore.learn.content import SYLLABUS
from veriscore.learn.schemas import (
    ChecklistItem,
    CoachResponse,
    CriterionName,
    Mark,
    WritingStats,
)

MAX_MARKS = 25
MAX_MARKS_PER_KIND = 5
LONG_SENTENCE = 40  # words
_ENOUGH_WORDS = 50  # below this, "no problem found" says nothing
_COPIED_RUN = 5  # words in a row shared with the question
_MAX_COPIED_SHARE = 0.4


@dataclass(frozen=True)
class _Rule:
    criterion: CriterionName
    lesson: str | None


# In order of priority: where two marks overlap, the kind that comes first wins.
RULES: dict[str, _Rule] = {
    "unsupported-figure": _Rule("tr", "t1-figures"),
    "double-conjunction": _Rule("gra", "gra-complex"),
    "fixed-phrase": _Rule("lr", "cc-linking"),
    "comma-splice": _Rule("gra", "gra-run-ons"),
    "verb-preposition": _Rule("lr", "lr-collocation"),
    "double-comparative": _Rule("gra", None),
    "agreement": _Rule("gra", "gra-agreement"),
    "plural-noun": _Rule("gra", "gra-agreement"),
    "uncountable-noun": _Rule("gra", "gra-articles"),
    "article": _Rule("gra", "gra-articles"),
    "repeated-word": _Rule("gra", None),
    "contraction": _Rule("lr", "lr-precision"),
    "lowercase-i": _Rule("gra", None),
    "lowercase-start": _Rule("gra", None),
    "spacing": _Rule("gra", None),
    "informal-word": _Rule("lr", "lr-precision"),
    "vague-word": _Rule("lr", "lr-precision"),
    "overused-word": _Rule("lr", "lr-repetition"),
    "long-sentence": _Rule("gra", "gra-run-ons"),
}
_PRIORITY = {kind: rank for rank, kind in enumerate(RULES)}


@dataclass(frozen=True)
class _Hit:
    start: int
    end: int
    kind: str
    message: str
    suggestion: str | None = None


@dataclass(frozen=True)
class _Word:
    text: str
    start: int
    end: int

    @cached_property
    def lower(self) -> str:
        return self.text.lower().replace("\u2019", "'")


@dataclass(frozen=True)
class _Sentence:
    text: str
    start: int
    words: tuple[_Word, ...]  # positions in the essay, like ``start``
    opens_paragraph: bool


def _short(text: str, limit: int = 60) -> str:
    """Text from the essay for a message. A "word" can be thousands of characters long."""
    text = " ".join(text[: limit * 2].split())
    return text if len(text) <= limit else text[:limit].rstrip() + "…"


def _quoted(items: Iterable[str]) -> str:
    return ", ".join(f"“{_short(item, 30)}”" for item in items)


def _like(original: str, replacement: str) -> str:
    """``replacement`` with the capital letter of ``original``."""
    return replacement[0].upper() + replacement[1:] if original[:1].isupper() else replacement


def _stem(word: str) -> str:
    """Singular form, good enough to count "city" and "cities" together."""
    word = word.removesuffix("'s")
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith("s") and not word.endswith(("ss", "us", "is")) and len(word) > 3:
        return word[:-1]
    return word


class _Essay:
    """The essay with newlines normalised, cut into words, sentences and paragraphs once."""

    def __init__(self, raw: str) -> None:
        self.text = normalize_newlines(raw)
        self.words = [_Word(m[0], m.start(), m.end()) for m in _TOKEN.finditer(self.text)]
        self.paragraphs = paragraphs(self.text)
        self.sentences = self._locate()
        alphabetic = [word.lower for word in self.words if not word.text[0].isdigit()]
        self.unique_share = len(set(alphabetic)) / len(alphabetic) if alphabetic else 0.0
        common = sum(word in STOPWORDS for word in alphabetic)
        self.english = bool(self.words) and common >= _MIN_STOPWORD_SHARE * len(self.words)

    def _locate(self) -> list[_Sentence]:
        found, cursor, w = [], 0, 0
        for text in sentences(self.text):
            start = self.text.index(text, cursor)
            opens = not found or "\n" in self.text[cursor:start]
            cursor = start + len(text)
            while w < len(self.words) and self.words[w].start < start:
                w += 1
            first = w
            while w < len(self.words) and self.words[w].start < cursor:
                w += 1
            found.append(_Sentence(text, start, tuple(self.words[first:w]), opens))
        return found

    @property
    def judgeable(self) -> bool:
        """Whether the absence of problems means something."""
        return self.english and len(self.words) >= _ENOUGH_WORDS

    def gap(self, i: int) -> str:
        """Text between word ``i`` and the next word, or up to the end."""
        end = self.words[i + 1].start if i + 1 < len(self.words) else len(self.text)
        return self.text[self.words[i].end : end]

    def spaced(self, i: int) -> bool:
        """Whether only spaces separate word ``i`` from a following word."""
        gap = self.gap(i) if i + 1 < len(self.words) else ""
        return bool(gap) and not gap.strip(" \t")


# --- Marks: typing ------------------------------------------------------------------------------

# "He said that that was fine", "the problems he had had", "what it is is unclear" are correct.
_LEGITIMATE_DOUBLES = frozenset("that had is her do very really so no ha many long".split())
# Words after which a lone lower-case "i" or "a" is a label ("type i", "group a").
_LABELLED = frozenset(
    "part type war phase chapter stage level grade group option plan section class category "
    "vitamin hepatitis school figure variable point answer".split()
)
_ABBREVIATED = frozenset(
    "etc max min est inc ltd co corp dept govt no vol pop avg approx vs al ca hr hrs km kg".split()
)
_SPACE_BEFORE = re.compile(r"(?<=[\w)])[ \t]+([,.;:!?])(?=\s|$)(?!\s\.)")
_SPACES_BETWEEN = re.compile(r"(?<=[\w,;)]) {2,}(?=[\w(])")


def _repeated_words(essay: _Essay) -> Iterator[_Hit]:
    skip_until = 0
    for i, (a, b) in enumerate(zip(essay.words, essay.words[1:], strict=False)):
        if a.lower != b.lower or a.text[0].isdigit() or a.lower in _LEGITIMATE_DOUBLES:
            continue
        name = a.text[0].isupper() and b.text[0].isupper()  # "Bora Bora"
        if a.start < skip_until or name or not essay.spaced(i):
            continue
        skip_until = b.end
        yield _Hit(
            a.start, b.end, "repeated-word", f"Từ “{_short(a.text, 30)}” bị gõ lặp hai lần liền "
            "nhau. Bạn bỏ bớt một từ nhé.", a.text,
        )


def _capitals(essay: _Essay) -> Iterator[_Hit]:
    for i, word in enumerate(essay.words):
        if word.text not in ("i", "i'm", "i've", "i'll", "i'd", "i\u2019m", "i\u2019ve",
                             "i\u2019ll", "i\u2019d"):
            continue
        labelled = i > 0 and essay.words[i - 1].lower in _LABELLED
        if len(word.text) > 1 or (essay.spaced(i) and not labelled
                                  and essay.text[word.start - 1 : word.start] != "("):
            yield _Hit(
                word.start, word.end, "lowercase-i",
                "Đại từ “I” luôn viết hoa, kể cả khi đứng giữa câu.", "I" + word.text[1:],
            )

    before = ""
    for sentence in essay.sentences:
        first = sentence.words[0]
        letter_first = not sentence.text[: first.start - sentence.start].strip("\"'\u201c\u2018")
        # A lone letter opens a list item ("a) ..."); inner capitals mean a name ("iPhone").
        is_word = len(first.text) > 1 and first.text.islower() and letter_first
        if is_word and _ends_sentence(before, sentence.opens_paragraph):
            yield _Hit(
                first.start, first.end, "lowercase-start",
                "Chữ cái đầu câu cần viết hoa.", first.text[0].upper() + first.text[1:],
            )
        before = sentence.text


def _ends_sentence(before: str, new_paragraph: bool) -> bool:
    """Whether the text before a sentence really ended one. Pasted lines may break anywhere."""
    if not before:
        return True
    if before[-1] not in ".!?" or before[-2:-1] in (".", "!", "?"):
        return False
    if new_paragraph:
        return True
    last = tokens(before[-20:])
    return bool(last) and len(last[-1]) > 1 and last[-1].lower() not in _ABBREVIATED


def _spacing(essay: _Essay) -> Iterator[_Hit]:
    for match in _SPACE_BEFORE.finditer(essay.text):
        yield _Hit(
            match.start(), match.end(), "spacing",
            f"Không để khoảng trắng trước dấu “{match[1]}”.", match[1],
        )
    for match in _SPACES_BETWEEN.finditer(essay.text):
        yield _Hit(
            match.start(), match.end(), "spacing",
            "Chỗ này thừa khoảng trắng, chỉ cần một dấu cách.", " ",
        )


# --- Marks: grammar -----------------------------------------------------------------------------

_CONSONANT_SOUND = re.compile(
    r"eu|ew|ubiq|ukr|ugand|urugu|urani|ural|urin|us[eu]|usa[bg]|ut[ei]|uto|uni(?![nmd])|unidir"
    r"|unanim"
    r"|(?:one|once|oneself)(?:-|$)"
)
_UNSURE_VOWEL = re.compile(r"unid|ur[au]")
_SILENT_H = re.compile(r"hour|honest|honor|honour|heir")
# "an historic", "an hotel" are old-fashioned but accepted; "herb" depends on the country.
_UNSURE_H = re.compile(r"hist|hotel|habit|hyst|herb|hallu|hered|heroi|hono")
_NOT_WORDS = frozenset(
    "url faq ngo ngos led lcd nato sos rsvp mri fbi lgbt hiv aids usa uk eu uv ufo".split()
)


def _vowel_sound(word: str) -> bool | None:
    """Whether a word starts with a vowel sound, or None when that is not certain."""
    if word[0].isdigit():
        whole = re.match(r"\d+", word)[0]
        if whole == "1" and "," in word:
            return None  # 1,100: "eleven hundred" or "one thousand one hundred"
        if whole in ("11", "18") or whole[0] == "8":
            return True
        return None if whole.startswith(("11", "18")) else False
    first = word.split("-")[0]
    lower = word.lower()
    if (
        len(first) < 2
        or any(char.isupper() for char in first[1:])
        or not first.isascii()
        or lower in _NOT_WORDS
        or not re.search(r"[aeiouy]", lower)
    ):
        return None
    if lower[0] in "aeiou":
        if _CONSONANT_SOUND.match(lower):
            return False
        return None if _UNSURE_VOWEL.match(lower) else True
    if lower[0] == "h":
        if _SILENT_H.match(lower):
            return True
        return None if _UNSURE_H.match(lower) else False
    return False


def _articles(essay: _Essay) -> Iterator[_Hit]:
    starts = {sentence.words[0].start for sentence in essay.sentences}
    for i, word in enumerate(essay.words[:-1]):
        if word.lower not in ("a", "an") or not essay.spaced(i):
            continue
        following = essay.words[i + 1]
        if following.lower in STOPWORDS - {"very", "more"}:
            continue  # "from a to b", or a different mistake ("a other")
        if word.text == "A" and word.start not in starts:
            continue  # "vitamin A increases"
        if word.lower == "a" and i and essay.words[i - 1].lower in _LABELLED:
            continue
        if _stem(following.lower) != following.lower:
            continue  # "cars an buses": a plural needs another correction
        vowel = _vowel_sound(following.text)
        if vowel is None or vowel == (word.lower == "an"):
            continue
        right = "an" if vowel else "a"
        sound = "nguyên âm" if vowel else "phụ âm"
        yield _Hit(
            word.start, word.end, "article",
            f"“{_short(following.text, 30)}” bắt đầu bằng âm {sound} khi đọc lên, nên dùng "
            f"“{right}”.", _like(word.text, right),
        )


_SINGULAR = {
    "person": "people", "child": "children", "woman": "women", "man": "men",
    "city": "cities", "country": "countries", "company": "companies", "family": "families",
    "university": "universities", "opportunity": "opportunities",
    **{
        noun: noun + "s"
        for noun in "student problem reason job car benefit advantage disadvantage school parent "
        "year worker teacher government factor way solution effect".split()
    },
}
# After these words the noun before them is complete, so "many student loans" is never marked.
_AFTER_NOUN = (
    r"(?=\s+(?:is|are|was|were|has|have|had|can|could|will|would|should|must|may|might|do|does"
    r"|who|that|which|in|on|at|to|of|from|with|because|when|if|than|why|ago)\b"
    r"|\s*[,.;:!?](?:\s|$))"
)
# Also verbs: "many benefit from it", "these factor in the cost", "many reason that ...".
_NOUN_OR_VERB = re.compile(
    r"(?:benefit|factor|reason)(?!\s+(?:is|are|was|were|has|have|why)\b)", re.IGNORECASE
)
_PLURAL_NOUN = re.compile(
    r"\b(many|several|various|these|those|one of the)[ ](" + "|".join(_SINGULAR) + r")\b"
    + _AFTER_NOUN,
    re.IGNORECASE,
)
_VERBS = {
    "is": "are", "was": "were", "has": "have", "does": "do", "thinks": "think",
    "believes": "believe", "says": "say", "wants": "want", "needs": "need", "likes": "like",
    "feels": "feel", "argues": "argue",
}
# "people" is the subject only at the start of a clause: "the number of people is" is correct.
_PEOPLE = re.compile(
    r"(?:(?:although|though|because|if|when|while|that|many|some|most|several|few|young|old"
    r"|elderly|rich|poor|local|other|vietnamese)[ ]){0,3}(?:people|children)[ ]"
    r"(" + "|".join(_VERBS) + r")\b",
    re.IGNORECASE,
)
_PEOPLE_INSIDE = re.compile(
    r"\b(?:because|although|if|when)[ ](?:(?:many|some|most|young|old)[ ])?(?:people|children)[ ]"
    r"(" + "|".join(_VERBS) + r")\b",
    re.IGNORECASE,
)
# Without "years": "several years is a long time" is correct.
_PLURAL_SUBJECT = re.compile(
    r"(?:many|some|most|several|these|those)[ ](?:"
    + "|".join(plural for plural in _SINGULAR.values() if plural != "years")
    + r")[ ](" + "|".join(_VERBS) + r")\b",
    re.IGNORECASE,
)
# "If it make" may be a subjunctive and "it need not" is correct, so neither is marked.
_BARE_VERB = (
    r"(?:it|he|she)[ ](make|help|give|cause|bring|want|reduce|improve|create|allow|provide"
    r"|need(?=[ ](?:to|an?|the|more|some|many)\b))\b"
)
_BARE_AT_START = re.compile(_BARE_VERB, re.IGNORECASE)
_BARE_INSIDE = re.compile(r"\b(?:because|although|when|since)[ ]" + _BARE_VERB, re.IGNORECASE)
_THERE_IS = re.compile(r"\bthere[ ](is|was)[ ](?:many|several)\b(?![ ]an?\b)", re.IGNORECASE)
# Without "older" or "younger": "more younger than older workers" is correct.
_COMPARATIVE = re.compile(
    r"\bmore[ ](better|worse|cheaper|easier|faster|bigger|larger|smaller|higher|lower|stronger"
    r"|weaker|harder|happier|healthier|safer|longer|shorter|busier)\b"
    r"(?=[ ](?:than|for|if|when|because|but)\b|\s*[,.;:!?](?:\s|$))",
    re.IGNORECASE,
)
_UNCOUNTABLE = {
    "informations": "information", "advices": "advice", "equipments": "equipment",
    "knowledges": "knowledge", "furnitures": "furniture", "homeworks": "homework",
    "softwares": "software", "luggages": "luggage", "childrens": "children",
}


def _agreement(essay: _Essay) -> Iterator[_Hit]:
    message = "Chủ ngữ ở đây là số nhiều nên động từ là “{}”, không phải “{}”."

    def hit(match: re.Match[str], offset: int = 0) -> _Hit:
        verb = match[1]
        right = _VERBS[verb.lower()]
        return _Hit(
            offset + match.start(1), offset + match.end(1), "agreement",
            message.format(right, verb.lower()), right,
        )

    def bare(match: re.Match[str], offset: int = 0) -> _Hit:
        verb = match[1].lower()
        return _Hit(
            offset + match.start(1), offset + match.end(1), "agreement",
            f"Chủ ngữ “it/he/she” là số ít nên động từ thêm “s”: “{verb}s”.", f"{verb}s",
        )

    for sentence in essay.sentences:
        text = sentence.text
        if match := _PEOPLE.match(text) or _PLURAL_SUBJECT.match(text):
            yield hit(match, sentence.start)
        if match := _BARE_AT_START.match(text):
            yield bare(match, sentence.start)
    for pattern in (_PEOPLE_INSIDE, _THERE_IS):
        for match in pattern.finditer(essay.text):
            yield hit(match)
    for match in _BARE_INSIDE.finditer(essay.text):
        yield bare(match)


def _nouns(essay: _Essay) -> Iterator[_Hit]:
    for match in _PLURAL_NOUN.finditer(essay.text):
        if match[1].lower() != "one of the" and _NOUN_OR_VERB.match(essay.text, match.start(2)):
            continue
        plural = _SINGULAR[match[2].lower()]
        yield _Hit(
            match.start(2), match.end(2), "plural-noun",
            f"Sau “{match[1].lower()}” là danh từ số nhiều: “{plural}”.", _like(match[2], plural),
        )
    for match in _COMPARATIVE.finditer(essay.text):
        word = match[1].lower()
        yield _Hit(
            match.start(), match.end(), "double-comparative",
            f"“{word}” đã là so sánh hơn nên không cần thêm “more”. Muốn nhấn mạnh, bạn có thể "
            f"viết “much {word}”.", _like(match[0], word),
        )
    for i, word in enumerate(essay.words):
        right = _UNCOUNTABLE.get(word.lower)
        if right is None or essay.gap(i)[:1] in ("'", "\u2019"):
            continue
        if word.lower == "childrens":
            yield _Hit(
                word.start, word.end, "plural-noun",
                "“children” đã là số nhiều của “child”, không thêm “s”.", _like(word.text, right),
            )
            continue
        # The words around it may have to change as well: "many informations are".
        before = essay.words[i - 1].lower if i else ""
        after = essay.words[i + 1].lower if i + 1 < len(essay.words) else ""
        alone = before not in {"many", "several", "few", "these", "those", "various"} and (
            after not in {"are", "were", "have"}
        )
        yield _Hit(
            word.start, word.end, "uncountable-noun",
            f"“{right}” là danh từ không đếm được, không thêm “s”. Khi cần đếm, dùng “a piece of” "
            "hoặc “some”; động từ đi kèm chia số ít.", _like(word.text, right) if alone else None,
        )


_SPLICE_WORDS = "however|therefore|moreover|furthermore|nevertheless|consequently"
_AUXILIARY = (
    "is|are|was|were|has|have|had|can|could|will|would|should|must|may|might|do|does|did"
)
_SPLICE = re.compile(
    rf",\s+({_SPLICE_WORDS})\b,?\s+(?:it|they|we|he|she|there|this)\s+(?:{_AUXILIARY})\b",
    re.IGNORECASE,
)
_CLAUSE_START = frozenset(
    "it they we he she i there this these those people the many some most".split()
)
_AUXILIARIES = frozenset(_AUXILIARY.split("|"))
_CONCESSION = re.compile(r"(although|though|even though|because)\b", re.IGNORECASE)
# "Because of the noise, so many people left" is correct.
_SECOND_CONJUNCTION = {
    "but": re.compile(r",\s+but\b(?!\s+(?:not|also|rather)\b)", re.IGNORECASE),
    "so": re.compile(
        r",\s+so\b(?!\s+(?:many|much|few|little|far|long|called|that)\b)(?=\s)", re.IGNORECASE
    ),
}


def _clauses(essay: _Essay) -> Iterator[_Hit]:
    """Only the first comma of a sentence is looked at: whatever stands before it is one clause."""
    for sentence in essay.sentences:
        text = sentence.text
        if len(sentence.words) > LONG_SENTENCE:
            opening = sentence.words[:5]
            yield _Hit(
                opening[0].start, opening[-1].end, "long-sentence",
                f"Câu bắt đầu ở đây dài {len(sentence.words)} từ. Người đọc dễ lạc ý, bạn thử tách "
                "thành hai câu.",
            )
        comma = text.find(",")
        if comma < 0:
            continue
        if opening := _CONCESSION.match(text):
            second = "so" if opening[1].lower() == "because" else "but"
            if match := _SECOND_CONJUNCTION[second].match(text, comma):
                yield _Hit(
                    sentence.start + match.start(), sentence.start + match.end(),
                    "double-conjunction",
                    f"Đã có “{opening[1]}” ở đầu câu thì không dùng thêm “{second}”. Mỗi cặp mệnh "
                    "đề chỉ cần một từ nối.", ",",
                )
        elif match := _SPLICE.match(text, comma):
            before = [w.lower for w in sentence.words if w.end <= sentence.start + comma]
            if (
                len(before) >= 4
                and before[0] in _CLAUSE_START
                and before[-1] not in _AUXILIARIES
                and _AUXILIARIES.intersection(before)
                and not _SUBORDINATORS.search(text[:comma])
                and not _RELATIVE.search(text[:comma])
            ):
                end = match.end(1) + (text[match.end(1)] == ",")
                word = match[1].lower()
                yield _Hit(
                    sentence.start + comma, sentence.start + end, "comma-splice",
                    f"Dấu phẩy không đủ để nối hai câu trọn vẹn bằng “{word}”. Dùng dấu chấm phẩy "
                    "hoặc tách thành hai câu.", f"; {word},",
                )


# --- Marks: vocabulary --------------------------------------------------------------------------

_CLAUSE = r"(?:(?<=[.!?;,]\s)|(?<=\n)|^)"
_OPENING = r"(?:(?<=[.!?]\s)|(?<=\n)|^)"
_FIXED = (
    (re.compile(_CLAUSE + r"(in the other hands?|on the other hands)\b", re.IGNORECASE),
     "on the other hand"),
    (re.compile(_OPENING + r"(in the contrary)\b(?=,)", re.IGNORECASE), "on the contrary"),
    (re.compile(_OPENING + r"(in the conclusion)\b(?=,)", re.IGNORECASE), "in conclusion"),
    (re.compile(_OPENING + r"(as the result)\b(?=,)", re.IGNORECASE), "as a result"),
    (re.compile(r"\b(according to me)\b", re.IGNORECASE), "in my opinion"),
    (re.compile(r"\b(nowaday)\b", re.IGNORECASE), "nowadays"),
)
# "about 20 ideas" is an amount, so a number after "about" is left alone. "They are considered
# about equal" and "emphasised on page 3" are correct, so those participles are missing.
_TRANSITIVE = re.compile(
    r"\b(discuss(?:es|ed|ing)?|mention(?:s|ed|ing)?|consider(?:s|ing)?)[ ]about\b"
    r"(?![ ](?:half|a (?:hundred|dozen|third|quarter|thousand)|two|three|four|five|six|seven"
    r"|eight|nine|ten)\b|[ ]\d)",
    re.IGNORECASE,
)
_COMPRISE = re.compile(r"\b(comprises?)[ ]of\b", re.IGNORECASE)
_EMPHASISE = re.compile(r"\b(emphasi[sz](?:es?|ing))[ ]on\b", re.IGNORECASE)


def _phrases_used(essay: _Essay) -> Iterator[_Hit]:
    for pattern, right in _FIXED:
        for match in pattern.finditer(essay.text):
            yield _Hit(
                match.start(1), match.end(1), "fixed-phrase", f"Cụm đúng là “{right}”.",
                _like(match[1], right),
            )
    for pattern in (_TRANSITIVE, _COMPRISE, _EMPHASISE):
        for match in pattern.finditer(essay.text):
            verb = match[1].lower()
            yield _Hit(
                match.start(), match.end(), "verb-preposition",
                f"“{verb}” đi thẳng với tân ngữ, không cần giới từ theo sau.", match[1],
            )


_CONTRACTIONS = {
    "don't": "do not", "can't": "cannot", "won't": "will not", "doesn't": "does not",
    "didn't": "did not", "isn't": "is not", "aren't": "are not", "wasn't": "was not",
    "weren't": "were not", "haven't": "have not", "hasn't": "has not", "hadn't": "had not",
    "couldn't": "could not", "shouldn't": "should not", "wouldn't": "would not",
    "mustn't": "must not", "needn't": "need not", "i'm": "I am", "you're": "you are",
    "we're": "we are", "they're": "they are", "i've": "I have", "you've": "you have",
    "we've": "we have", "they've": "they have", "i'll": "I will", "you'll": "you will",
    "we'll": "we will", "they'll": "they will", "it'll": "it will", "let's": "let us",
    # "is" or "has", "would" or "had": the full form depends on what follows.
    **dict.fromkeys(("it's", "that's", "there's", "he's", "she's", "what's", "i'd", "they'd",
                     "we'd", "you'd", "ain't")),
}
_IT_IS = frozenset(
    "a an the not very also important clear necessary difficult hard easy better true possible "
    "essential impossible undeniable".split()
)
_INFORMAL = {
    "kids": ("children", "“kids” là từ khẩu ngữ. Trong bài viết học thuật nên dùng “children”."),
    "kid": ("child", "“kid” là từ khẩu ngữ. Trong bài viết học thuật nên dùng “child”."),
    "gonna": ("going to", "“gonna” chỉ dùng khi nói. Hãy viết “going to”, hoặc gọn hơn là “will”."),
    "wanna": ("want to", "“wanna” chỉ dùng khi nói. Hãy viết “want to”."),
    "gotta": (None, "“gotta” chỉ dùng khi nói. Hãy viết “have to” hoặc “must”."),
    "cuz": ("because", "“cuz” là cách viết tắt khi nhắn tin. Hãy viết “because”."),
    "stuff": (None, "“stuff” vừa thân mật vừa mơ hồ. Hãy gọi tên cụ thể thứ bạn muốn nói."),
    "guys": (None, "“guys” là từ khẩu ngữ. Thử “people”, “men” hoặc tên nhóm người cụ thể."),
    "awesome": (None, "“awesome” là từ khẩu ngữ. Thử “impressive” hoặc “excellent”."),
    "ok": (None, "“ok” là từ khẩu ngữ. Thử “acceptable” hoặc “satisfactory”."),
    "okay": (None, "“okay” là từ khẩu ngữ. Thử “acceptable” hoặc “satisfactory”."),
}
_LOTS = re.compile(r"\b(?:a lot of|(?<!parking )(?<!car )lots of)\b", re.IGNORECASE)
_VAGUE = {
    "good": "good", "bad": "bad", "nice": "nice", "big": "big", "thing": "thing",
    "things": "thing",
}
_VAGUE_HINT = {
    "good": "“beneficial”, “effective” hoặc “valuable”",
    "bad": "“harmful”, “damaging” hoặc “inadequate”",
    "nice": "“pleasant” hoặc “attractive”",
    "big": "“significant”, “major” hoặc “considerable”",
    "thing": "một danh từ cụ thể như “factor”, “issue” hoặc “activity”",
}


def _informal(essay: _Essay) -> Iterator[_Hit]:
    questions = {
        w.start for s in essay.sentences if s.text.endswith("?") for w in s.words
    }
    for i, word in enumerate(essay.words):
        following = essay.words[i + 1].lower if i + 1 < len(essay.words) else ""
        if word.lower in _CONTRACTIONS:
            full = _CONTRACTIONS[word.lower]
            if word.lower == "it's":
                full = "it is" if following in _IT_IS else None
                extra = " Nếu muốn nói “của nó” thì viết “its”, không có dấu nháy."
            else:
                extra = ""
            # "Why don't we" does not become "Why do not we".
            if word.start in questions:
                full = None
            shown = f"dạng đầy đủ “{full}”" if full else "dạng đầy đủ"
            yield _Hit(
                word.start, word.end, "contraction",
                f"Bài viết học thuật tránh dạng viết tắt “{word.text}”. Hãy dùng {shown}.{extra}",
                _like(word.text, full) if full else None,
            )
        elif word.lower in _INFORMAL:
            right, message = _INFORMAL[word.lower]
            possessive = essay.gap(i)[:1] in ("'", "\u2019")
            yield _Hit(
                word.start, word.end, "informal-word", message,
                _like(word.text, right) if right and not possessive else None,
            )
    for match in _LOTS.finditer(essay.text):
        yield _Hit(
            match.start(), match.end(), "informal-word",
            f"“{match[0].lower()}” không sai nhưng nghe giống văn nói. Thử “many” hoặc “a large "
            "number of” với danh từ đếm được, “much” hoặc “a great deal of” với danh từ không "
            "đếm được.",
        )


def _vague(essay: _Essay) -> Iterator[_Hit]:
    counts = Counter(_VAGUE[w.lower] for w in essay.words if w.lower in _VAGUE)
    for word in essay.words:
        lemma = _VAGUE.get(word.lower)
        if lemma and counts[lemma] >= 3:
            yield _Hit(
                word.start, word.end, "vague-word",
                f"“{lemma}” xuất hiện {counts[lemma]} lần và nghĩa khá chung chung. Thử "
                f"{_VAGUE_HINT[lemma]}, tùy ý bạn muốn nói.",
            )


# Ordinary words that any essay repeats, and the units of a chart.
_UNREMARKABLE = frozenset(
    """people person many much however therefore while whereas although because since since even
    like also well still first second another without within among million billion thousand per
    cent percent percentage year number figure proportion amount period time use make take get
    government country world society life cannot become often result example instance opinion
    overall hand contrast""".split()
)


def _overused(essay: _Essay, known: str) -> dict[str, list[_Word]]:
    """Up to two content words used too often, leaving out the topic words in ``known``."""
    # Five letters are enough to join "transport" and "transportation". Joining too much only
    # hides a mark.
    topic = {word.lower()[:5] for word in tokens(known)}
    uses: dict[str, list[_Word]] = defaultdict(list)
    for word in essay.words:
        lower = word.lower
        if len(lower) < 4 or lower[0].isdigit() or lower in STOPWORDS or lower in _VAGUE:
            continue
        stem = _stem(lower)
        if stem in _UNREMARKABLE or lower in _UNREMARKABLE or lower[:5] in topic:
            continue
        uses[stem].append(word)
    limit = max(5, round(0.025 * len(essay.words)))
    often = sorted((-len(words), stem) for stem, words in uses.items() if len(words) >= limit)
    return {stem: uses[stem] for _, stem in often[:2]}


def _overused_hits(overused: dict[str, list[_Word]]) -> Iterator[_Hit]:
    for stem, words in overused.items():
        for word in words[1:]:  # the first use is fine
            yield _Hit(
                word.start, word.end, "overused-word",
                f"Bạn dùng “{_short(stem, 30)}” {len(words)} lần. Thử thay một vài chỗ bằng từ "
                "đồng nghĩa, đại từ (it, they, this) hoặc viết lại câu.",
            )


# --- Marks: figures -----------------------------------------------------------------------------

_CALCULATION = re.compile(
    r"\b(?:by|differences?|gap|total|combined|together|more|less|fewer|higher|lower|points?|sum"
    r"|period|decades?|years|times|rise of|increase of|growth of|fall of|drop of|decrease of"
    r"|decline of)\b",
    re.IGNORECASE,
)
_SENTENCE_END = re.compile(r"[.!?]\s|\n")
_MAX_DESCRIBED = 40


def _digits_value(text: str) -> float:
    found = re.search(r"\d[\d,]*(?:\.\d+)?", text)
    return float(found[0].replace(",", "")) if found else float("nan")


def _doubtful_figures(essay: str, description: str, report: FactualReport | None) -> list[_Hit]:
    """Figures of the essay, as sent, that the description neither states nor explains.

    Looser than the report: units may be left out ("from 20 to 45%"), results of a calculation
    ("rose by 25%") are accepted when they fit two described figures, and years inside the
    described range are fine.
    """
    if report is None:
        return []
    described = extract_numbers(description)
    values = {ref.value for ref in described if ref.kind != "year"}
    values |= {_digits_value(ref.text) for ref in described if ref.text[0].isdigit()}
    years = sorted({ref.value for ref in described if ref.kind == "year"})
    derived: set[float] = set()
    if len(values) <= _MAX_DESCRIBED:
        for a, b in combinations(sorted(values), 2):
            derived |= {b - a, a + b}
            if a > 0:
                derived |= {100 * (b - a) / a, 100 * (b - a) / b, b / a}
    stated, computed = sorted(values), sorted(derived)
    spans = {b - a for a, b in combinations(years[:_MAX_DESCRIBED], 2)}

    def close(value: float, targets: list[float], tolerance: float) -> bool:
        i = bisect_left(targets, value)  # the nearest targets are the neighbours
        return any(
            abs(value - t) <= tolerance * max(abs(t), 1.0) for t in targets[max(i - 1, 0) : i + 1]
        )

    hits = []
    for number in report.numbers:
        if number.supported or not number.text[0].isdigit():  # "the two countries" is no figure
            continue
        if number.kind == "year":
            decade = essay[number.end : number.end + 1] == "s"
            if not years or years[0] <= number.value <= years[-1] or decade:
                continue
        before = essay[max(0, number.start - 24) : number.start]
        tolerance = APPROXIMATE_TOLERANCE if _APPROXIMATION.search(before) else 0.01
        if any(close(v, stated, tolerance) for v in (number.value, _digits_value(number.text))):
            continue
        # Only words of the same sentence say that a figure was calculated.
        context = (
            _SENTENCE_END.split(essay[max(0, number.start - 40) : number.start])[-1]
            + _SENTENCE_END.split(essay[number.end : number.end + 40])[0]
        )
        if _CALCULATION.search(context) and (
            close(number.value, computed, 0.03) or number.value in spans
        ):
            continue
        hits.append(
            _Hit(
                number.start, number.end, "unsupported-figure",
                f"Mình không thấy “{_short(number.text, 30)}” trong phần mô tả hình. Bạn xem lại "
                "số này; nếu là số tự tính thì kiểm tra lại phép tính.",
            )
        )
    return hits


# --- Choosing marks -----------------------------------------------------------------------------

_SOURCES: tuple[Callable[[_Essay], Iterator[_Hit]], ...] = (
    _repeated_words, _capitals, _spacing, _articles, _agreement, _nouns, _clauses,
    _phrases_used, _informal, _vague,
)


def _without_overlaps(hits: list[_Hit], length: int) -> list[_Hit]:
    taken = bytearray(length)
    kept = []
    for hit in sorted(hits, key=lambda h: (_PRIORITY[h.kind], h.start, h.end)):
        if hit.start < hit.end and taken.find(1, hit.start, hit.end) < 0:
            taken[hit.start : hit.end] = b"\1" * (hit.end - hit.start)
            kept.append(hit)
    return sorted(kept, key=lambda h: h.start)


def _spread(hits: list[_Hit]) -> list[_Hit]:
    """At most ``MAX_MARKS``, taken evenly along the essay within each kind."""
    by_kind: dict[str, list[_Hit]] = defaultdict(list)
    for hit in hits:
        by_kind[hit.kind].append(hit)
    allowed = MAX_MARKS_PER_KIND
    while allowed > 1 and sum(min(len(g), allowed) for g in by_kind.values()) > MAX_MARKS:
        allowed -= 1
    chosen = []
    for group in by_kind.values():
        n = min(len(group), allowed)
        chosen += [group[(2 * k + 1) * len(group) // (2 * n)] for k in range(n)]
    return sorted(chosen, key=lambda h: h.start)[:MAX_MARKS]


# --- Checklist ----------------------------------------------------------------------------------

_ASKS_POSITION = re.compile(
    r"\byour (?:own )?(?:opinion|view|position)|\bdo you (?:agree|think|believe)|to what extent"
    r"|\boutweigh|\bpositive or (?:a )?negative|\bagree or disagree",
    re.IGNORECASE,
)
_POSITION = re.compile(
    r"\bin my (?:own )?(?:opinion|view)\b|\bfrom my (?:perspective|point of view)\b"
    r"|\bmy (?:own )?(?:opinion|view|position) is\b|\bpersonally\b|\bi am (?:\w+ )?in favou?r\b"
    r"|\bi am (?:\w+ )?(?:convinced|against)\b|\bthis essay (?:will )?(?:\w+ )?(?:argue|agree"
    r"|disagree|support)s?\b"
    r"|\bi (?:(?:do|not|don['\u2019]t|would|will|also|still|tend|to|\w+ly)[ ]){0,4}"
    r"(?:believe|think|agree|disagree|argue|support|feel|contend|maintain|side)\b",
    re.IGNORECASE,
)
# "The benefits outweigh the costs" is a position, "whether the benefits outweigh ..." is not.
_WEIGHED = re.compile(r"\boutweighs?\b", re.IGNORECASE)
_NOT_OWN = re.compile(r"\b(?:whether|if|some|others|many)\b", re.IGNORECASE)
_CONCLUSION = _phrases(
    ("in short", "all things considered", "taking everything into account", "ultimately",
     "to summarise", "to summarize", "on balance", "for these reasons", "for the reasons")
)
_OVERVIEW = _phrases(
    ("it is clear", "it is evident", "it is noticeable", "it is apparent",
     "it can be seen", "it can be clearly seen", "as can be seen", "generally", "in short",
     "to summarise", "to summarize", "at first glance", "the most striking", "the most noticeable",
     "the most notable", "looking at the chart as a whole", "broadly")
)
_PROCESS = re.compile(r"\b(?:process|stages|steps|life cycle|diagram)\b", re.IGNORECASE)


def _item(
    id: str, criterion: CriterionName, ok: bool, label: str, detail: str, lesson: str | None = None
) -> ChecklistItem:
    return ChecklistItem(
        id=id, criterion=criterion, ok=ok, label=label, detail=detail, lesson_id=lesson
    )


def _unjudged(essay: _Essay) -> str:
    if len(essay.words) < _ENOUGH_WORDS:
        return (
            f"Bài mới có {len(essay.words)} từ nên chưa đủ để xét mục này. Viết thêm rồi kiểm tra "
            "lại nhé."
        )
    return "Phần này chỉ xét được bài viết bằng tiếng Anh, mà văn bản bạn gửi chưa giống như vậy."


def _length_item(essay: _Essay, task: TaskType, process: bool) -> ChecklistItem:
    n, minimum = len(essay.words), MIN_WORDS[task]
    comfortable = {"task1": 220, "task2": 350}[task]
    if n < minimum:
        detail = (
            f"Bài có {n} từ, còn thiếu {minimum - n} từ so với mức tối thiểu {minimum}. Bạn thêm "
            + ("một so sánh hoặc một chi tiết đáng chú ý từ hình." if task == "task1"
               else "lời giải thích và ví dụ cho ý đang có, thay vì thêm ý mới.")
        )
    elif n <= comfortable:
        detail = f"Bài có {n} từ, đạt mức tối thiểu {minimum} mà vẫn gọn."
    else:
        detail = (
            f"Bài có {n} từ, đã vượt mức tối thiểu {minimum}. Viết dài hơn không được thêm điểm, "
            "nên hãy chừa vài phút để soát lỗi."
        )
    lesson = "t2-develop" if task == "task2" else "t1-process" if process else "t1-compare"
    return _item("length", "tr", n >= minimum, "Đủ số từ yêu cầu", detail, lesson)


def _position(paragraph: str) -> re.Match[str] | None:
    if match := _POSITION.search(paragraph):
        return match
    weighed = (_WEIGHED.search(s) for s in sentences(paragraph) if not _NOT_OWN.search(s))
    return next((match for match in weighed if match), None)


def _position_item(essay: _Essay) -> ChecklistItem:
    label = "Nêu rõ quan điểm của bạn"
    places = [(i, m) for i, p in enumerate(essay.paragraphs) if (m := _position(p))]
    if not places:
        return _item(
            "position", "tr", False, label,
            "Chưa thấy câu nào nêu rõ quan điểm. Đề hỏi ý kiến của bạn, nên hãy trả lời thẳng ngay "
            "ở mở bài, ví dụ bằng “I believe that ...”, rồi nhắc lại ở kết bài.", "t2-thesis",
        )
    i, match = places[0]
    if i == 0:
        detail = f"Quan điểm xuất hiện ngay từ mở bài (“{_short(match[0], 40)}”). "
        detail += (
            "Bạn còn quay lại quan điểm ở cuối bài, người đọc theo dõi rất dễ."
            if len(places) > 1 and places[-1][0] == len(essay.paragraphs) - 1
            else "Nhớ giữ đúng quan điểm này đến hết bài."
        )
    else:
        detail = (
            f"Quan điểm có trong bài (“{_short(match[0], 40)}”) nhưng đến đoạn {i + 1} mới thấy. "
            "Đưa nó lên mở bài thì người đọc biết hướng đi của bạn sớm hơn."
        )
    return _item("position", "tr", True, label, detail, "t2-thesis")


def _overview_item(essay: _Essay) -> ChecklistItem:
    label = "Có câu tổng quan (overview)"
    for sentence in essay.sentences:
        if match := _CLOSING.match(sentence.text) or _OVERVIEW.match(sentence.text):
            detail = f"Có câu tổng quan mở đầu bằng “{_short(match[0], 40)}”. "
            numbers = extract_numbers(sentence.text)
            if any(n.kind != "year" and n.text[0].isdigit() for n in numbers):
                detail += (
                    "Câu này đang kèm số liệu; phần tổng quan chỉ cần nói xu hướng hoặc điểm nổi "
                    "bật, số cụ thể để cho thân bài."
                )
            else:
                detail += "Bạn nói được bức tranh chung trước khi đi vào số liệu, rất đúng hướng."
            return _item("overview", "tr", True, label, detail, "t1-overview")
    return _item(
        "overview", "tr", False, label,
        "Chưa thấy câu nào tóm tắt đặc điểm nổi bật nhất của hình. Thêm một hoặc hai câu bắt đầu "
        "bằng “Overall, ...” ngay sau mở bài, chưa cần số liệu.", "t1-overview",
    )


def _copied(intro: list[str], prompt: list[str]) -> tuple[float, list[str]]:
    """Share of ``intro`` inside word runs shared with the prompt, and the longest such run."""
    n = _COPIED_RUN
    known = {tuple(prompt[i : i + n]) for i in range(len(prompt) - n + 1)}
    copied = [False] * len(intro)
    for i in range(len(intro) - n + 1):
        if tuple(intro[i : i + n]) in known:
            copied[i : i + n] = [True] * n
    longest: list[str] = []
    run: list[str] = []
    for word, shared in zip(intro, copied, strict=True):
        run = [*run, word] if shared else []
        longest = run if len(run) > len(longest) else longest
    return sum(copied) / max(len(intro), 1), longest


def _introduction_item(essay: _Essay, prompt: str, task: TaskType) -> ChecklistItem:
    label = "Mở bài diễn đạt lại đề bằng lời của bạn"
    lesson = "t2-thesis" if task == "task2" else "t1-overview"
    intro = [w.lower() for w in tokens(essay.paragraphs[0])[:80]] if essay.paragraphs else []
    share, run = _copied(intro, [w.lower() for w in tokens(prompt)])
    if share > _MAX_COPIED_SHARE:
        shown = " ".join(run[:10]) + (" ..." if len(run) > 10 else "")
        return _item(
            "introduction", "lr", False, label,
            f"Khoảng {share:.0%} mở bài trùng nguyên văn với đề, ví dụ “{_short(shown, 80)}”. Thử "
            "đổi cấu trúc câu trước, rồi mới thay từ đồng nghĩa.", lesson,
        )
    if not essay.judgeable:
        return _item("introduction", "lr", False, label, _unjudged(essay))
    detail = (
        f"Mở bài còn giữ một cụm dài của đề (“{_short(' '.join(run), 80)}”), phần còn lại là lời "
        "của bạn. Viết lại nốt cụm đó thì càng tốt."
        if run else "Mở bài không chép cụm dài nào từ đề, bạn đã tự diễn đạt lại."
    )
    return _item("introduction", "lr", True, label, detail, lesson)


def _paragraph_item(essay: _Essay, task: TaskType) -> ChecklistItem:
    n = len(essay.paragraphs)
    low, high = (4, 5) if task == "task2" else (3, 5)
    shape = (
        "mở bài, hai hoặc ba đoạn thân bài, kết bài" if task == "task2"
        else "mở bài, tổng quan, hai đoạn chi tiết"
    )
    if n < low:
        detail = f"Bài mới chia {n} đoạn. Bố cục dễ đọc là: {shape}. Xuống dòng khi sang ý mới."
    elif n > high:
        detail = (
            f"Bài có {n} đoạn, hơi vụn. Gộp các đoạn cùng nói về một ý; bố cục gọn là: {shape}."
        )
    else:
        detail = f"Bài chia {n} đoạn, đúng kiểu bố cục người đọc chờ đợi: {shape}."
    return _item(
        "paragraphs", "cc", low <= n <= high, "Chia đoạn rõ ràng", detail, "cc-paragraphs"
    )


def _balance_item(essay: _Essay, task: TaskType) -> ChecklistItem:
    label = "Các đoạn cân đối"
    lengths = [len(tokens(p)) for p in essay.paragraphs]
    if task == "task2":
        lesson, body = "t2-balance", lengths[1:-1]
        if len(body) < 2:
            return _item(
                "balance", "cc", False, label,
                "Chưa có ít nhất hai đoạn thân bài để so sánh. Mỗi ý chính nên có một đoạn riêng "
                "với lời giải thích và ví dụ.", lesson,
            )
        shortest, longest = min(body), max(body)
        ok = shortest * 2 >= longest
        where = body.index(shortest) + 2
        detail = (
            f"Các đoạn thân bài dài từ {shortest} đến {longest} từ, ý nào cũng được phát triển "
            "tương đương nhau." if ok else
            f"Đoạn {where} chỉ có {shortest} từ trong khi đoạn thân bài dài nhất có {longest} từ. "
            "Thêm giải thích hoặc ví dụ cho đoạn ngắn."
        )
        return _item("balance", "cc", ok, label, detail, lesson)
    share = max(lengths, default=0) / max(sum(lengths), 1)
    ok = len(lengths) > 1 and share <= 0.6
    detail = (
        f"Đoạn dài nhất chiếm {share:.0%} số từ, không đoạn nào ôm hết chi tiết." if ok else
        f"Một đoạn đang chiếm {share:.0%} số từ của bài. Tách phần chi tiết thành hai đoạn theo "
        "nhóm đối tượng hoặc theo giai đoạn."
    )
    return _item("balance", "cc", ok, label, detail, "cc-paragraphs")


def _conclusion_item(essay: _Essay) -> ChecklistItem:
    label = "Có đoạn kết bài"
    last = essay.paragraphs[-1] if len(essay.paragraphs) > 1 else ""
    match = _CLOSING.match(last) or _CONCLUSION.match(last)
    n = len(tokens(last))
    if match and n >= 15:
        detail = f"Đoạn cuối mở bằng “{_short(match[0], 40)}” và khép lại bài trong {n} từ."
        return _item("conclusion", "tr", True, label, detail, "t2-conclusion")
    detail = (
        f"Đoạn kết mới có {n} từ. Hãy trả lời lại câu hỏi và gom hai ý chính trong một hoặc hai "
        "câu trọn vẹn." if match else
        "Chưa nhận ra đoạn kết bài. Thêm một đoạn ngắn bắt đầu bằng “In conclusion, ...” để trả "
        "lời lại câu hỏi, không thêm ý mới."
    )
    return _item("conclusion", "tr", False, label, detail, "t2-conclusion")


# The model's feature list is short and fixed. Feedback also knows the other common ones, so that
# an essay which uses "by contrast" is not told to add a contrast.
_ALSO_LINKING = {
    "additive": ("besides", "what is more", "as well as"),
    "contrast": ("by contrast", "while", "but", "yet", "despite", "in spite of", "even though",
                 "nonetheless", "conversely", "compared with", "compared to"),
    "causal": ("since", "due to", "owing to", "hence", "as a consequence", "for this reason"),
    "sequential": ("first", "second", "next", "after that", "afterwards", "followed by"),
    "exemplification": ("to illustrate", "in particular"),
    "conclusion": ("to conclude", "in general", "in short"),
}
_LINKING = {name: _phrases((*items, *_ALSO_LINKING[name])) for name, items in CONNECTIVES.items()}
_TRY_NEXT = {
    "task1": {"contrast": "whereas", "sequential": "after that"},
    "task2": {"contrast": "however", "causal": "therefore", "exemplification": "for example"},
}


def _linking(essay: _Essay) -> tuple[int, list[str], int]:
    """Categories used (of six), distinct expressions and sentences that open with one."""
    found: list[str] = []
    kinds = 0
    for pattern in _LINKING.values():
        used = {" ".join(m[0].lower().split()) for m in pattern.finditer(essay.text)}
        kinds += bool(used)
        found += sorted(used)
    opening = sum(
        any(pattern.match(s.text) for pattern in _CONNECTIVES.values()) for s in essay.sentences
    )
    return kinds, found, opening


def _linking_item(essay: _Essay, task: TaskType) -> ChecklistItem:
    label = "Từ nối đa dạng, không lạm dụng"
    kinds, found, opening = _linking(essay)
    n = len(essay.sentences)
    if n >= 5 and opening > n / 2:
        return _item(
            "linking", "cc", False, label,
            f"{opening} trên {n} câu mở đầu bằng từ nối nên nhịp văn hơi máy móc. Bỏ bớt vài từ, "
            "hoặc nối ý bằng “this”, “these” và danh từ tóm tắt.", "cc-reference",
        )
    if not essay.judgeable:
        return _item("linking", "cc", False, label, _unjudged(essay))
    needed = 3 if task == "task2" else 2
    shown = _quoted(found[:5])
    if kinds >= needed:
        detail = (
            f"Bạn dùng {len(found)} từ nối thuộc {kinds} nhóm ý khác nhau, như {shown}, và không "
            "đặt chúng ở đầu mọi câu."
        )
    else:
        ideas = _quoted(
            word for name, word in _TRY_NEXT[task].items() if not _LINKING[name].search(essay.text)
        ) or "“as a result”"
        detail = (f"Mới thấy {shown}. " if found else "Chưa thấy từ nối quen thuộc nào. ") + (
            f"Thử thêm quan hệ ý khác khi hợp nghĩa, chẳng hạn {ideas}."
        )
    return _item("linking", "cc", kinds >= needed, label, detail, "cc-linking")


def _repetition_item(essay: _Essay, overused: dict[str, list[_Word]]) -> ChecklistItem:
    label = "Không lặp từ quá nhiều"
    if overused:
        words = ", ".join(f"“{_short(w, 30)}” ({len(uses)} lần)" for w, uses in overused.items())
        return _item(
            "repetition", "lr", False, label,
            f"Lặp nhiều nhất, không tính từ khóa của đề: {words}. Thay vài chỗ bằng từ đồng nghĩa "
            "hoặc đại từ.", "lr-repetition",
        )
    if not essay.judgeable:
        return _item("repetition", "lr", False, label, _unjudged(essay))
    return _item(
        "repetition", "lr", True, label,
        f"Ngoài từ khóa của đề, không từ nào bị lặp dày. {essay.unique_share:.0%} số từ trong bài "
        "là từ khác nhau.", "lr-repetition",
    )


def _register_item(essay: _Essay, hits: list[_Hit]) -> ChecklistItem:
    label = "Văn phong phù hợp bài viết học thuật"
    found = [h for h in hits if h.kind in ("contraction", "informal-word")]
    if found:
        shown = dict.fromkeys(essay.text[h.start : h.end].lower() for h in found)
        return _item(
            "register", "lr", False, label,
            f"Có {len(found)} chỗ giống văn nói: {_quoted(list(shown)[:4])}. Dùng dạng đầy đủ và "
            "từ trung tính hơn.", "lr-precision",
        )
    if not essay.judgeable:
        return _item("register", "lr", False, label, _unjudged(essay))
    return _item(
        "register", "lr", True, label,
        "Không thấy dạng viết tắt như “don't” hay từ khẩu ngữ quen thuộc, giọng văn giữ được sự "
        "trang trọng.", "lr-precision",
    )


def _complex_share(essay: _Essay) -> float:
    used = sum(
        bool(_SUBORDINATORS.search(s.text) or _RELATIVE.search(s.text)) for s in essay.sentences
    )
    return used / max(len(essay.sentences), 1)


def _sentence_item(essay: _Essay) -> ChecklistItem:
    label = "Kết hợp câu đơn và câu phức"
    lengths = [len(s.words) for s in essay.sentences]
    too_long = sum(n > LONG_SENTENCE for n in lengths)
    if essay.english and too_long:
        return _item(
            "sentences", "gra", False, label,
            f"Có {too_long} câu dài hơn {LONG_SENTENCE} từ (dài nhất {max(lengths)} từ). Tách ở "
            "chỗ chuyển ý để câu dễ kiểm soát hơn.", "gra-run-ons",
        )
    if not essay.judgeable:
        return _item("sentences", "gra", False, label, _unjudged(essay))
    share = _complex_share(essay)
    used = round(share * len(lengths))
    if share < 0.25:
        detail = (
            f"{used} trên {len(lengths)} câu có mệnh đề phụ. Ghép vài câu ngắn bằng “although”, "
            "“because”, “while” hoặc “which”."
        )
    elif share > 0.9 and len(lengths) >= 5:
        detail = (
            f"{used} trên {len(lengths)} câu là câu phức, cho thấy bạn dùng được mệnh đề phụ. Xen "
            "vài câu ngắn để nhấn ý chính."
        )
    else:
        detail = (
            f"{used} trên {len(lengths)} câu có mệnh đề phụ, câu ngắn nhất {min(lengths)} từ và "
            f"dài nhất {max(lengths)} từ. Nhịp câu có thay đổi."
        )
    return _item("sentences", "gra", share >= 0.25, label, detail, "gra-complex")


# Kinds counted as slips of grammar or typing. The rest are matters of style or content.
_SLIP_NAMES = {
    "double-conjunction": "thừa liên từ", "fixed-phrase": "sai cụm cố định",
    "comma-splice": "nối câu bằng dấu phẩy", "verb-preposition": "thừa giới từ",
    "double-comparative": "so sánh kép", "agreement": "hòa hợp chủ vị",
    "plural-noun": "thiếu số nhiều", "uncountable-noun": "danh từ không đếm được",
    "article": "a/an", "repeated-word": "gõ lặp từ", "lowercase-i": "“i” viết thường",
    "lowercase-start": "đầu câu chưa viết hoa", "spacing": "khoảng trắng",
}


def _slips_item(essay: _Essay, hits: list[_Hit]) -> ChecklistItem:
    label = "Soát lỗi ngữ pháp và lỗi gõ"
    counts = Counter(h.kind for h in hits if h.kind in _SLIP_NAMES)
    if counts:
        shown = ", ".join(f"{_SLIP_NAMES[kind]} ({n})" for kind, n in counts.most_common(4))
        lesson = next(
            (RULES[k].lesson for k, _ in counts.most_common() if RULES[k].lesson), None
        )
        return _item(
            "slips", "gra", False, label,
            f"Tìm thấy {sum(counts.values())} chỗ nên xem lại: {shown}. Sửa lần lượt theo các chỗ "
            "đánh dấu trong bài.", lesson,
        )
    if not essay.judgeable:
        return _item("slips", "gra", False, label, _unjudged(essay))
    return _item(
        "slips", "gra", True, label,
        "Không gặp lỗi nào trong nhóm máy kiểm tra được (a/an, số nhiều, viết hoa, khoảng trắng, "
        "...). Máy không bắt được mọi lỗi, nên bạn vẫn nên tự đọc lại một lượt.",
    )


def _figures_item(essay: str, report: FactualReport, hits: list[_Hit]) -> ChecklistItem:
    label = "Số liệu khớp với hình"
    used = sum(n.kind != "year" and n.text[0].isdigit() for n in report.numbers)
    if hits:
        shown = _quoted(list(dict.fromkeys(essay[h.start : h.end] for h in hits))[:4])
        detail = (
            f"Có {len(hits)} chỗ ghi số không thấy trong mô tả hình: {shown}. Đối chiếu lại với "
            "hình trước khi nộp."
        )
    elif not used:
        detail = (
            "Bài chưa dẫn số liệu nào từ hình. Chọn vài con số tiêu biểu (cao nhất, thấp nhất, "
            "điểm đầu và cuối) để làm bằng chứng."
        )
    else:
        detail = (
            f"Bài dẫn số liệu ở {used} chỗ và không chỗ nào lệch với mô tả hình. Máy chỉ so con "
            "số, nên bạn tự kiểm tra xem số có gắn đúng đối tượng không."
        )
    return _item("figures", "tr", bool(used and not hits), label, detail, "t1-figures")


# --- Next lessons -------------------------------------------------------------------------------

# How much a failed item matters for what to learn next.
_WEIGHTS = {
    "position": 6, "overview": 6, "figures": 5, "paragraphs": 5, "conclusion": 5, "slips": 4,
    "sentences": 4, "linking": 4, "introduction": 3, "repetition": 3, "length": 3, "balance": 2,
    "register": 2,
}
_COURSE_ORDER = {
    lesson: i for i, lesson in enumerate(x for lessons in SYLLABUS.values() for x in lessons)
}
_NEXT = {
    "task1": ["t1-compare", "t1-trends", "gra-complex"],
    "task2": ["t2-develop", "lr-collocation", "cc-reference"],
    "process": ["t1-process", "cc-reference", "gra-complex"],
}


def _next_lessons(checklist: list[ChecklistItem], marks: list[Mark], kind: str) -> list[str]:
    scores: Counter[str] = Counter()
    for item in checklist:
        if not item.ok and item.lesson_id:
            scores[item.lesson_id] += _WEIGHTS[item.id]
    if not scores and not marks:
        return list(_NEXT[kind])
    for lesson, n in Counter(mark.lesson_id for mark in marks if mark.lesson_id).items():
        scores[lesson] += min(n, 3)
    ranked = sorted(scores, key=lambda lesson: (-scores[lesson], _COURSE_ORDER[lesson]))
    return (ranked or _NEXT[kind])[:3]


# --- Entry point --------------------------------------------------------------------------------


def coach(service: ScoringService, request: PredictRequest) -> CoachResponse:
    """Prediction, writing statistics, checklist, marks in the text and what to learn next.

    Marks are ordered and never overlap. Their spans are code points of ``request.essay``.
    """
    prediction = service.predict(request)
    task = prediction.task_type
    report = service._factual(request, task)
    essay = _Essay(request.essay)
    process = task == "task1" and bool(_PROCESS.search(request.prompt))

    hits: list[_Hit] = []
    overused: dict[str, list[_Word]] = {}
    if essay.english:  # the patterns mean nothing in another language
        overused = _overused(essay, f"{request.prompt}\n{request.image_description}")
        hits = [hit for source in _SOURCES for hit in source(essay)]
        hits += _overused_hits(overused)
    offsets = _newline_offsets(request.essay)
    figures = _doubtful_figures(request.essay, request.image_description, report)
    placed = [
        _Hit(offsets[h.start], offsets[h.end], h.kind, h.message, h.suggestion) for h in hits
    ]
    chosen = _spread(_without_overlaps(figures + placed, len(request.essay)))
    marks = [
        Mark(
            start=h.start, end=h.end, kind=h.kind, criterion=RULES[h.kind].criterion,
            message=h.message, suggestion=h.suggestion, lesson_id=RULES[h.kind].lesson,
        )
        for h in chosen
    ]

    checklist = [_length_item(essay, task, process)]
    if task == "task1":
        checklist.append(_overview_item(essay))
        if report is not None:
            checklist.append(_figures_item(request.essay, report, figures))
    elif _ASKS_POSITION.search(request.prompt):
        checklist.append(_position_item(essay))
    checklist += [
        _introduction_item(essay, request.prompt, task),
        _paragraph_item(essay, task),
        _balance_item(essay, task),
    ]
    if task == "task2":
        checklist.append(_conclusion_item(essay))
    checklist += [
        _linking_item(essay, task),
        _repetition_item(essay, overused),
        _register_item(essay, hits),
        _sentence_item(essay),
        _slips_item(essay, hits),
    ]

    n = len(essay.words)
    stats = WritingStats(
        words=n,
        minimum_words=MIN_WORDS[task],
        sentences=len(essay.sentences),
        paragraphs=len(essay.paragraphs),
        words_per_sentence=round(n / max(len(essay.sentences), 1), 1),
        unique_word_share=round(essay.unique_share, 3),
        complex_sentence_share=round(_complex_share(essay), 3),
        linking_kinds=_linking(essay)[0],
    )
    return CoachResponse(
        prediction=prediction,
        stats=stats,
        checklist=checklist,
        marks=marks,
        factual=report,
        next_lessons=_next_lessons(checklist, marks, "process" if process else task),
    )
