"""The learning content: complete, well formed and free of common authoring slips."""

import re

import pytest

from veriscore.features.factual import extract_numbers
from veriscore.learn.content import (
    LESSON_IDS,
    SYLLABUS,
    Check,
    Choice,
    Slider,
    Visual,
    Word,
    Write,
    load_prompts,
    load_unit,
    load_words,
    passes,
)

UNITS = [load_unit(unit) for unit in SYLLABUS]
LESSONS = [lesson for unit in UNITS for lesson in unit.lessons]
PROMPTS = load_prompts()
WORDS = load_words()


def texts(value):
    """Every string inside a dumped model."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from texts(item)
    elif isinstance(value, list | tuple):
        for item in value:
            yield from texts(item)


def test_units_match_the_syllabus():
    assert {u.id: tuple(x.id for x in u.lessons) for u in UNITS} == SYLLABUS
    assert len(LESSON_IDS) == len(LESSONS) == 24


@pytest.mark.parametrize("lesson", LESSONS, ids=lambda lesson: lesson.id)
def test_lesson_teaches_by_doing(lesson):
    kinds = [step.kind for step in lesson.steps]
    assert kinds[0] != "info"
    assert kinds[-1] == "write"
    assert "info info" not in " ".join(kinds)
    assert len(set(kinds) - {"info"}) >= 4
    for step in lesson.steps:
        options = getattr(step, "options", None) or getattr(step, "segments", None) or []
        assert all(option.feedback for option in options)


def test_the_position_of_the_answer_gives_nothing_away():
    places = [
        next(i for i, option in enumerate(step.options) if option.correct)
        for lesson in LESSONS for step in lesson.steps
        if step.kind == "choice" and sum(option.correct for option in step.options) == 1
    ]
    assert len(places) > 40
    assert max(places.count(place) for place in set(places)) < 0.45 * len(places)


def test_markup_is_closed_and_there_are_no_leftovers():
    models = [*UNITS, *PROMPTS, *WORDS]
    for text in (text for model in models for text in texts(model.model_dump())):
        assert text.count("**") % 2 == 0, text
        assert text.replace("**", "").count("*") % 2 == 0, text
        assert not re.search(r"TODO|TBD|lorem|https?://|<\w+>", text, re.IGNORECASE), text


def test_writing_questions():
    assert len({p.id for p in PROMPTS}) == len(PROMPTS)
    by_task = {task: [p for p in PROMPTS if p.task == task] for task in ("task1", "task2")}
    assert min(map(len, by_task.values())) >= 8
    assert {p.visual.type for p in by_task["task1"]} == {"line", "bar", "pie", "table", "process"}
    for prompt in by_task["task1"]:
        described = {ref.value for ref in extract_numbers(prompt.image_description)}
        scale = 1000 if prompt.visual.unit == "thousand" else 1
        drawn = {value * scale for series in prompt.visual.series for value in series.values}
        assert drawn <= described, prompt.id
        assert all(label in prompt.image_description for label in prompt.visual.x)
        if prompt.visual.type == "pie":
            assert sum(prompt.visual.series[0].values) == 100


def test_words():
    assert len({w.id for w in WORDS}) == len({w.term for w in WORDS}) == len(WORDS)
    for word in WORDS:
        assert word.term.removeprefix("be ").lower() in word.example.lower(), word.term
    # The writing page offers the words of the question's topic and of its task.
    topics = {w.topic for w in WORDS}
    assert {"Lập luận", "Mô tả số liệu"} <= topics
    assert {p.topic for p in PROMPTS} <= topics


def test_checks_look_for_whole_words():
    contains = Check(label="x", type="includes_any", value=["as", "don't"])
    assert passes(contains, "As it rained, we left.")
    assert passes(contains, "I don\u2019t know.")
    assert not passes(contains, "The gas was last.")


@pytest.mark.parametrize(
    ("model", "data"),
    [
        (Choice, {"kind": "choice", "options": [{"text": "a"}, {"text": "b"}]}),
        (Slider, {"kind": "slider", "min": 0, "max": 9, "step": 2, "answer": 5, "tolerance": 1}),
        (Write, {"kind": "write", "sample": "Too short.",
                 "checks": [{"label": "x", "type": "min_words", "value": 5}]}),
        (Visual, {"type": "bar", "title": "t", "x": ["a", "b"],
                  "series": [{"name": "s", "values": [1]}]}),
        (Word, {"id": "Bad Id", "term": "t", "meaning": "m", "example": "e", "topic": "t"}),
    ],
)
def test_broken_content_is_refused(model, data):
    base = {"prompt": "p", "explain": "e"} if model in (Choice, Slider, Write) else {}
    with pytest.raises(ValueError):
        model.model_validate(base | data)
