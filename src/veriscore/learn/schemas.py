"""Response of ``POST /api/v1/coach``. The request is a ``PredictRequest``."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from veriscore.api.schemas import FactualReport, PredictResponse, _Schema

CriterionName = Literal["tr", "cc", "lr", "gra"]


class Mark(_Schema):
    """A place in the essay worth another look. ``message`` is Vietnamese."""

    start: int = Field(ge=0)  # character span in the essay as sent
    end: int = Field(ge=0)
    kind: str  # stable slug, e.g. "repeated-word"
    criterion: CriterionName
    message: str
    suggestion: str | None = None  # replacement text, only when the fix is mechanical
    lesson_id: str | None = None


class ChecklistItem(_Schema):
    id: str
    criterion: CriterionName
    ok: bool
    label: str  # Vietnamese, what is checked
    detail: str  # Vietnamese, what was found and what to do
    lesson_id: str | None = None


class WritingStats(_Schema):
    words: int
    minimum_words: int
    sentences: int
    paragraphs: int
    words_per_sentence: float
    unique_word_share: float = Field(ge=0, le=1)
    complex_sentence_share: float = Field(ge=0, le=1)
    linking_kinds: int = Field(ge=0)


class CoachResponse(_Schema):
    """The score keeps its own ``model_tier`` and warnings. The rest is rule-based, not a grade."""

    prediction: PredictResponse
    stats: WritingStats
    checklist: list[ChecklistItem]
    marks: list[Mark]  # ordered by start, not overlapping
    factual: FactualReport | None = None
    next_lessons: list[str] = Field(max_length=3)
