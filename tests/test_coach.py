"""Rule-based writing feedback: what is marked, and above all what is not."""

import time

import pytest

from veriscore.api.schemas import PredictRequest
from veriscore.api.service import ScoringService
from veriscore.learn.coach import MAX_MARKS, MAX_MARKS_PER_KIND, RULES, coach
from veriscore.learn.content import LESSON_IDS, load_prompts

PROMPT = (
    "Some people think cities should spend money on public transport rather than on new roads. "
    "To what extent do you agree or disagree?"
)
GOOD = """\
Many cities now have to choose between building roads and improving buses and trains. I believe \
that public transport deserves most of the money, although a few roads will still be needed.

The main reason is that a full bus carries as many passengers as forty cars. When a city adds a \
reliable bus lane, commuters who used to drive can leave their vehicles at home, and traffic \
becomes lighter for everyone. New roads, by contrast, tend to fill up within a few years because \
they encourage more driving. For example, a ring road in a growing city may be crowded again \
before the loan that paid for it has been repaid.

There is also a question of fairness. Older residents, students and low-income workers often \
cannot afford an automobile, so they depend on a useful and honest public service. If the budget \
goes only to motorways, these groups gain an hour of waiting and very little else. A network of \
trains gives them access to jobs, hospitals and universities.

However, roads should not be forgotten. Ambulances, delivery vans and rural families still rely \
on them, and an unsafe bridge has to be repaired whatever the cost. The problem is, however, that \
repairs and expansion are often confused. Maintaining what exists is a sensible use of funds, \
whereas adding lanes rarely solves congestion.

In conclusion, I largely agree that public transport should come first. Governments can keep \
existing roads safe while investing the greater part of the budget in services that more people \
can use."""
CHART = "Bus use: 20% in 2000, 45% in 2010. Car use: 80% in 2000, 55% in 2010."


@pytest.fixture(scope="module")
def feedback(tmp_path_factory):
    service = ScoringService(tmp_path_factory.mktemp("no_models"))

    def run(essay, prompt=PROMPT, description="", task="task2"):
        return coach(
            service,
            PredictRequest(
                prompt=prompt, essay=essay, image_description=description, task_type=task
            ),
        )

    return run


def marks(result, essay):
    return [(mark.kind, essay[mark.start : mark.end], mark.suggestion) for mark in result.marks]


def items(result):
    return {item.id: item for item in result.checklist}


def test_a_good_essay_is_left_alone(feedback):
    result = feedback(GOOD)
    assert result.marks == []
    assert [item.id for item in result.checklist if not item.ok] == []
    assert len(result.next_lessons) == 3
    assert result.stats.paragraphs == 5
    assert result.stats.words >= result.stats.minimum_words == 250


@pytest.mark.parametrize(
    ("kind", "sentence", "marked", "suggestion"),
    [
        ("repeated-word", "The bus stops in the the city.", "the the", "the"),
        ("lowercase-i", "In my view i think it is fine.", "i", "I"),
        ("lowercase-start", "It is cheap. the bus is slow.", "the", "The"),
        ("spacing", "It is cheap , and it is fast.", " ,", ","),
        ("article", "It takes a hour to get there.", "a", "an"),
        ("article", "It is an useful idea for the town.", "an", "a"),
        ("agreement", "Many cities is growing in the south.", "is", "are"),
        ("agreement", "People thinks that it is safe.", "thinks", "think"),
        ("agreement", "It is good because it make the city safe.", "make", "makes"),
        ("agreement", "There is many problems in the city.", "is", "are"),
        ("plural-noun", "There are many problem in the city.", "problem", "problems"),
        ("plural-noun", "It is safer for the childrens in the city.", "childrens", "children"),
        ("uncountable-noun", "We need more informations in the city.", "informations",
         "information"),
        ("double-comparative", "The bus is more cheaper than the car.", "more cheaper", "cheaper"),
        ("double-conjunction", "Although it is fast, but it is not safe.", ", but", ","),
        ("comma-splice", "The bus is very cheap, however, it is slow.", ", however,",
         "; however,"),
        ("verb-preposition", "We should discuss about the city.", "discuss about", "discuss"),
        ("fixed-phrase", "In the other hand, it is not cheap.", "In the other hand",
         "On the other hand"),
        ("contraction", "The city can't pay for it.", "can't", "cannot"),
        ("informal-word", "The kids in the city are not safe.", "kids", "children"),
    ],
)
def test_common_errors_are_marked(feedback, kind, sentence, marked, suggestion):
    assert (kind, marked, suggestion) in marks(feedback(sentence), sentence)


@pytest.mark.parametrize(
    "sentence",
    [
        "He said that that was the best thing in the city.",
        "The problems they had had were in the past.",
        "This is a university in the city, and it takes an hour.",
        "It is a one-way street, an honest mistake and a European idea.",
        "The number of people is growing in the city.",
        "One of the people who was there is my friend.",
        "Several years is a long time to wait for the bus.",
        "It is vital that it make sense, and if it need be, we can wait.",
        "Does it make the city safe for the people?",
        "Many student loans are not cheap for the family.",
        "Many benefit from it, and these factor in the cost.",
        "There are more younger than older workers in the city.",
        "Because of the noise, so many people left the city.",
        "The bus is, however, slow in the city.",
        "They are considered about equal in the city.",
        "It is about 5 p.m. and the bus is late.",
        "Vitamin A increases when you eat this.",
    ],
)
def test_correct_sentences_are_not_marked(feedback, sentence):
    assert marks(feedback(sentence), sentence) == []


def test_spans_count_code_points_of_the_essay_as_sent(feedback):
    essay = "It is fun \U0001f600 for all.\r\n\r\nWe live in the the city,\r\nand it is a old city."
    result = feedback(essay)
    assert marks(result, essay) == [("repeated-word", "the the", "the"), ("article", "a", "an")]


def test_marks_are_ordered_apart_and_limited(feedback):
    essay = "i think that that the the kids can't discuss about a old city , and it is . " * 40
    result = feedback(essay)
    assert len(result.marks) <= MAX_MARKS
    kinds = [mark.kind for mark in result.marks]
    assert max(kinds.count(kind) for kind in kinds) <= MAX_MARKS_PER_KIND
    assert all(
        a.start < a.end <= b.start for a, b in zip(result.marks, result.marks[1:], strict=False)
    )


def test_checklist_names_what_is_missing(feedback):
    result = feedback("Buses are cheap. Trains are fast. Cars are not good for the air in a city.")
    missing = {key for key, item in items(result).items() if not item.ok}
    assert {"length", "position", "paragraphs", "conclusion"} <= missing
    assert 1 <= len(result.next_lessons) <= 3


def test_copying_the_question_is_noticed(feedback):
    result = feedback(PROMPT + "\n\n" + GOOD)
    assert not items(result)["introduction"].ok


def test_task1_figures_are_compared_with_the_chart(feedback):
    essay = (
        "The chart shows how people travelled in 2000 and 2010.\n\nOverall, bus use rose while car "
        "use fell.\n\nBus use increased from 20 to 45%, a rise of 25 percentage points. Car use "
        "dropped to 35% in 2010."
    )
    result = feedback(essay, "The chart shows travel. Summarise it.", CHART, "task1")
    assert [m[:2] for m in marks(result, essay)] == [("unsupported-figure", "35%")]
    assert not items(result)["figures"].ok
    assert items(result)["overview"].ok
    assert "position" not in items(result)


def test_linking_advice_fits_the_essay(feedback):
    essay = "The bus is cheap. By contrast, the car is not. " * 8
    detail = items(feedback(essay))["linking"].detail
    assert "by contrast" in detail
    assert "however" not in detail
    chart = items(feedback("The bus is cheap in the city. " * 10, task="task1"))["linking"].detail
    assert "whereas" in chart
    assert "for example" not in chart


def test_every_question_of_the_app_can_be_answered(feedback):
    for prompt in load_prompts():
        result = feedback(GOOD, prompt.prompt, prompt.image_description, prompt.task)
        assert result.prediction.task_type == prompt.task
        has_figures = bool(prompt.visual and prompt.visual.series)  # a process has none
        assert ("figures" in items(result)) == has_figures


def test_other_languages_are_not_corrected(feedback):
    result = feedback("Giao thông công cộng rất quan trọng đối với người dân thành phố lớn. " * 8)
    assert result.marks == []


def test_links_lead_to_lessons(feedback):
    assert {rule.lesson for rule in RULES.values()} - {None} <= LESSON_IDS
    for essay in (GOOD, "It is cheap. " * 30, "word " * 5):
        result = feedback(essay)
        linked = [x.lesson_id for x in [*result.checklist, *result.marks] if x.lesson_id]
        assert set(linked + result.next_lessons) <= LESSON_IDS


@pytest.mark.parametrize(
    "unit", ["e.g. ", "A ", "it is, however, ", "the ", "don't ", "because people ", "a" + " " * 40]
)
def test_the_longest_essay_is_quick(feedback, unit):
    essay = (unit * 20000)[:20000]
    started = time.perf_counter()
    feedback(essay)
    assert time.perf_counter() - started < 10
