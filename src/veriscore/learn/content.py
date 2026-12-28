"""Schema and loader of the learning content in ``veriscore/web/content``.

The API validates the files against these models and serves them at ``/api/v1/course``. Interface
text is Vietnamese; the English being taught stays English.

``body``, ``prompt`` and ``explain`` support ``**bold**``, ``*italic*`` and blank lines between
paragraphs. Nothing else is interpreted.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

CONTENT_DIR = Path(__file__).resolve().parents[1] / "web" / "content"

Criterion = Literal["tr", "cc", "lr", "gra"]
Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Slug = Annotated[str, StringConstraints(pattern=r"^[a-z0-9]+(?:-[a-z0-9]+)*$")]

# The order of the course. Feedback on essays links to these IDs.
SYLLABUS: dict[str, tuple[str, ...]] = {
    "foundations": ("f-criteria", "f-tasks", "f-question-types", "f-plan"),
    "task2": ("t2-thesis", "t2-paragraph", "t2-develop", "t2-balance", "t2-conclusion"),
    "coherence": ("cc-linking", "cc-reference", "cc-paragraphs"),
    "vocabulary": ("lr-repetition", "lr-collocation", "lr-precision"),
    "grammar": ("gra-complex", "gra-run-ons", "gra-agreement", "gra-articles"),
    "task1": ("t1-overview", "t1-trends", "t1-compare", "t1-figures", "t1-process"),
}
LESSON_IDS = frozenset(lesson for lessons in SYLLABUS.values() for lesson in lessons)
BLANK = "___"


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Series(_Model):
    name: Text
    values: list[float] = Field(min_length=1)


class Visual(_Model):
    """A chart or table drawn from its data, or the stages of a process."""

    type: Literal["line", "bar", "pie", "table", "process"]
    title: Text
    unit: str = ""  # "%", "million", ...
    x: list[Text] = Field(min_length=2)  # categories, years, or the stages of a process
    series: list[Series] = Field(default_factory=list)

    @model_validator(mode="after")
    def _shape(self) -> Visual:
        if (self.type == "process") != (not self.series):
            raise ValueError("a process has no series, every other visual needs one")
        if any(len(s.values) != len(self.x) for s in self.series):
            raise ValueError("every series needs one value per x")
        if self.type == "pie" and len(self.series) != 1:
            raise ValueError("a pie has exactly one series")
        return self


class _Step(_Model):
    visual: Visual | None = None


class _Question(_Step):
    prompt: Text
    explain: Text  # shown after the answer, right or wrong


class Info(_Step):
    kind: Literal["info"]
    title: Text
    body: Text
    example: str = ""  # English sample, shown set apart


class Option(_Model):
    text: Text
    correct: bool = False
    feedback: str = ""  # why this option is right or wrong


class Choice(_Question):
    """Pick one option, or all correct ones if several are correct."""

    kind: Literal["choice"]
    passage: str = ""
    options: list[Option] = Field(min_length=2, max_length=6)

    @model_validator(mode="after")
    def _answers(self) -> Choice:
        correct = sum(option.correct for option in self.options)
        if not 0 < correct < len(self.options):
            raise ValueError("some options, but not all, must be correct")
        if len({option.text for option in self.options}) != len(self.options):
            raise ValueError("options must differ")
        return self


class Tap(_Question):
    """Tap the correct segments of a text. Segments joined by spaces form the text."""

    kind: Literal["tap"]
    segments: list[Option] = Field(min_length=2)

    @model_validator(mode="after")
    def _answers(self) -> Tap:
        if not 0 < sum(s.correct for s in self.segments) < len(self.segments):
            raise ValueError("some segments, but not all, must be correct")
        return self


class Order(_Question):
    """Put items in order. ``items`` is the correct order; the app shuffles them."""

    kind: Literal["order"]
    items: list[Text] = Field(min_length=3, max_length=7)

    @model_validator(mode="after")
    def _unique(self) -> Order:
        if len(set(self.items)) != len(self.items):
            raise ValueError("items must differ")
        return self


class Fill(_Question):
    """Fill the blanks (``___``) in ``template`` from a word bank."""

    kind: Literal["fill"]
    template: Text
    answers: list[Text] = Field(min_length=1, max_length=4)  # one per blank, in order
    distractors: list[Text] = Field(min_length=1, max_length=5)

    @model_validator(mode="after")
    def _blanks(self) -> Fill:
        if self.template.count(BLANK) != len(self.answers):
            raise ValueError("one answer per blank is needed")
        if set(self.answers) & set(self.distractors):
            raise ValueError("a distractor equals an answer")
        return self


class Match(_Question):
    """Pair each left item with its right item."""

    kind: Literal["match"]
    pairs: list[tuple[Text, Text]] = Field(min_length=3, max_length=5)

    @model_validator(mode="after")
    def _unique(self) -> Match:
        if any(len(set(side)) != len(self.pairs) for side in zip(*self.pairs, strict=True)):
            raise ValueError("the items on each side must differ")
        return self


class Slider(_Question):
    """Estimate a number, usually from the visual."""

    kind: Literal["slider"]
    min: float
    max: float
    step: float = Field(gt=0)
    answer: float
    tolerance: float = Field(ge=0)
    unit: str = ""

    @model_validator(mode="after")
    def _range(self) -> Slider:
        if not self.min < self.answer < self.max:
            raise ValueError("the answer must lie inside the range")
        steps = (self.answer - self.min) / self.step
        if abs(steps - round(steps)) > 1e-6:
            raise ValueError("the slider cannot reach the answer")
        return self


class Check(_Model):
    """A condition the app can verify without judging the writing."""

    label: Text
    type: Literal["min_words", "max_words", "includes_any", "excludes_all"]
    value: int | list[Text]

    @model_validator(mode="after")
    def _value(self) -> Check:
        if self.type.endswith("_words") != isinstance(self.value, int):
            raise ValueError("word counts take a number, the other checks a list of phrases")
        return self


class Write(_Question):
    """Write one to three sentences, then compare them with a sample."""

    kind: Literal["write"]
    passage: str = ""
    checks: list[Check] = Field(min_length=1, max_length=4)
    sample: Text

    @model_validator(mode="after")
    def _sample_passes(self) -> Write:
        for check in self.checks:
            if not passes(check, self.sample):
                raise ValueError(f"the sample fails its own check: {check.label}")
        return self


def passes(check: Check, text: str) -> bool:
    """Same rule as ``checkText`` in the web app: whole words, ignoring case."""
    if check.type == "min_words":
        return len(text.split()) >= check.value
    if check.type == "max_words":
        return len(text.split()) <= check.value
    text = text.replace("\u2019", "'")  # phones type curly apostrophes
    found = any(
        re.search(rf"(?<!\w){re.escape(phrase)}(?!\w)", text, re.IGNORECASE)
        for phrase in check.value
    )
    return found if check.type == "includes_any" else not found


Step = Annotated[
    Info | Choice | Tap | Order | Fill | Match | Slider | Write, Field(discriminator="kind")
]


class Lesson(_Model):
    id: Slug
    title: Text
    goal: Text  # what the learner can do afterwards, one sentence
    minutes: int = Field(ge=2, le=15)
    criterion: Criterion
    steps: list[Step] = Field(min_length=6, max_length=12)

    @model_validator(mode="after")
    def _mostly_doing(self) -> Lesson:
        if sum(step.kind != "info" for step in self.steps) < 5:
            raise ValueError("a lesson needs at least five interactive steps")
        return self


class Unit(_Model):
    id: Slug
    title: Text
    summary: Text
    lessons: list[Lesson]


class WritingPrompt(_Model):
    """An original question, never one from a published test."""

    id: Slug
    task: Literal["task1", "task2"]
    title: Text
    topic: Text
    level: Literal[1, 2, 3]
    prompt: Text
    visual: Visual | None = None
    image_description: str = ""  # Task 1: every figure of the visual in words
    questions: list[Text] = Field(min_length=2, max_length=5)  # to think about before writing
    outline: list[Text] = Field(min_length=3, max_length=5)  # one hint per paragraph

    @model_validator(mode="after")
    def _task1_has_visual(self) -> WritingPrompt:
        is_task1 = self.task == "task1"
        if is_task1 != (self.visual is not None) or is_task1 != bool(self.image_description):
            raise ValueError("Task 1, and only Task 1, needs a visual and its description")
        return self


class Word(_Model):
    id: Slug
    term: Text
    meaning: Text  # Vietnamese
    example: Text  # English sentence that contains the term
    topic: Text
    note: str = ""  # usage: grammar pattern, register, common mistake


class Course(_Model):
    units: list[Unit]
    prompts: list[WritingPrompt]
    words: list[Word]


def _read(path: Path) -> object:
    return json.loads(path.read_text(encoding="utf-8"))


def load_unit(unit_id: str, folder: Path = CONTENT_DIR) -> Unit:
    return Unit.model_validate(_read(folder / "units" / f"{unit_id}.json"))


def load_prompts(folder: Path = CONTENT_DIR) -> list[WritingPrompt]:
    return [WritingPrompt.model_validate(item) for item in _read(folder / "prompts.json")]


def load_words(folder: Path = CONTENT_DIR) -> list[Word]:
    return [Word.model_validate(item) for item in _read(folder / "words.json")]
