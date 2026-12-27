"""Phase 2 tests: text units, legacy, linguistic and factual features, fold-safe selection."""

import copy
import math

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.exceptions import NotFittedError

from veriscore.config import load_config
from veriscore.data.ingest import load_dataset
from veriscore.features.build import build_features
from veriscore.features.factual import (
    FACTUAL_FEATURES,
    extract_factual_features,
    extract_trends,
    ground,
)
from veriscore.features.legacy import (
    BASE_FEATURES,
    GOLDEN_FEATURES,
    extract_base_features,
    pairwise_interactions,
)
from veriscore.features.linguistic import (
    cohesion,
    extract_linguistic_features,
    hdd,
    mtld,
    readability,
    syntax_proxies,
)
from veriscore.features.selection import FoldSafeSelector
from veriscore.features.text import count_syllables, paragraphs, sentences, tokens

EDGE_TEXTS = [
    "", " \n\t ", "word", "?!...", "12 50% 1990", "a" * 5000, "the " * 400,
    "Caf\u00e9 \u4f60\u597d \U0001f600",
    "No full stop at all and it just keeps going", "One.\r\n\r\nTwo.\rThree.", "x\n" * 300,
]


# --- Text units --------------------------------------------------------------------------------


def test_sentences_and_paragraphs() -> None:
    text = "Sales rose 3.5% in the U.K. market, e.g. cars. then they fell.Prices (oil, etc.) rose."
    assert sentences(text) == [
        "Sales rose 3.5% in the U.K. market, e.g. cars.",
        "then they fell.",
        "Prices (oil, etc.) rose.",
    ]
    assert paragraphs("A.\r\n\r\nB.\rC.\n") == ["A.", "B.", "C."]
    assert tokens("It didn\u2019t cost 1,250 well-known euros.") == [
        "It", "didn\u2019t", "cost", "1,250", "well-known", "euros",
    ]


@pytest.mark.parametrize(
    ("word", "expected"),
    [
        ("the", 1), ("table", 2), ("changes", 2), ("wanted", 2), ("changed", 1), ("hundred", 2),
        ("statement", 2), ("management", 3), ("science", 2), ("variety", 4), ("situation", 4),
        ("language", 2), ("social", 2), ("material", 4), ("technique", 2), ("museum", 3),
        ("didn't", 2), ("don't", 1), ("caf\u00e9", 2), ("well-known", 2), ("responsibility", 6),
        ("1990", 1), ("", 1),
    ],
)
def test_syllables(word, expected) -> None:
    assert count_syllables(word) == expected


# --- Legacy ------------------------------------------------------------------------------------


def test_legacy_counts() -> None:
    assert len(BASE_FEATURES) == len(set(BASE_FEATURES)) == 22
    assert len(GOLDEN_FEATURES) == len(set(GOLDEN_FEATURES)) == 11
    assert set(GOLDEN_FEATURES) - set(BASE_FEATURES) == {"deberta_pred"}

    rng = np.random.default_rng(0)
    values = rng.uniform(1, 9, (4, 11))
    base = pd.DataFrame(values, columns=list(GOLDEN_FEATURES), index=[3, 1, 7, 5])
    pairs = pairwise_interactions(base)
    assert pairs.shape == (4, 176) and pairs.columns.is_unique
    kinds = [sum(tag in name for name in pairs) for tag in ("__sq", "__x__", "__div__")]
    assert kinds == [11, 55, 110]
    assert pairs.index.equals(base.index)
    np.testing.assert_allclose(pairs["ttr__sq"], base["ttr"] ** 2)
    np.testing.assert_allclose(pairs["word_count__x__smog"], base["word_count"] * base["smog"])
    np.testing.assert_allclose(pairs["smog__div__ttr"], base["smog"] / (base["ttr"] + 1e-6))


def test_interactions_without_the_neural_prediction() -> None:
    base = pd.DataFrame(np.ones((2, 22)), columns=list(BASE_FEATURES))
    pairs = pairwise_interactions(base)
    assert pairs.shape[1] == 10 + 45 + 90
    assert not any("deberta_pred" in name for name in pairs)
    with pytest.raises(ValueError, match="smog"):
        pairwise_interactions(base.drop(columns="smog"))


def test_guarded_interactions_stay_small_near_zero_denominators() -> None:
    base = pd.DataFrame(np.full((2, 11), 50.0), columns=list(GOLDEN_FEATURES))
    base["flesch_ease"] = [0.0, -1e-6]
    raw = pairwise_interactions(base, mode="legacy")
    guarded = pairwise_interactions(base, mode="guarded")
    assert list(raw) == list(guarded)
    assert np.isfinite(raw).all(axis=None)
    assert raw["word_count__div__flesch_ease"].min() > 1e7
    assert guarded.abs().max(axis=None) <= 50
    assert guarded["flesch_ease__x__smog"].iloc[1] < 0  # the sign survives


def test_base_feature_values() -> None:
    essay = 'He said "yes" ; the the cat  sat . why? Yes!\nIt is an extraordinary opportunity.'
    f = extract_base_features(essay, "Is the cat happy?")
    assert tuple(f) == BASE_FEATURES
    expected = {
        "char_count": len(essay), "word_count": 14, "sentence_count": 4, "paragraph_count": 2,
        "question_marks": 1, "exclamation_marks": 1, "semicolons": 1, "quotes": 2,
        "avg_sent_len": 14 / 4, "n_complex": 2, "unique_words": 12, "ttr": 12 / 14,
        "long_word_ratio": 2 / 14, "err_double_space": 1, "err_space_punct": 2,
        "err_lower_start": 1, "err_repeated": 1,
        "prompt_overlap_count": 3, "prompt_overlap_ratio": 3 / 4,
    }
    assert {name: f[name] for name in expected} == pytest.approx(expected)
    # 14 alphabetic words, 4 sentences, 2 complex words, 22 syllables.
    assert f["gunning_fog"] == pytest.approx(0.4 * (14 / 4 + 200 / 14))
    assert f["flesch_ease"] == pytest.approx(206.835 - 1.015 * 14 / 4 - 84.6 * 22 / 14)


def test_line_endings_do_not_change_features() -> None:
    text = "First part here.\n\nSecond part here."
    windows = text.replace("\n", "\r\n")
    assert extract_base_features(text, "p") == extract_base_features(windows, "p")


def test_smog_short_text_nonzero() -> None:
    sentence = "The population increased dramatically. "
    smog = [extract_base_features(sentence * n, "")["smog"] for n in (1, 3, 10, 29, 30, 31)]
    assert min(smog) > 3.1291
    # Same density of long words: no jump at the 30-sentence mark.
    assert smog[1:] == pytest.approx([1.0430 * math.sqrt(60) + 3.1291] * 5)
    assert readability(sentence * 10)["smog"] == pytest.approx(smog[2])


# --- Linguistic --------------------------------------------------------------------------------


@pytest.mark.parametrize("text", EDGE_TEXTS)
def test_features_finite_on_edge_text(text) -> None:
    reference = {
        **extract_base_features("A normal essay. It has two sentences.", "A prompt."),
        **extract_linguistic_features("A normal essay. It has two sentences.", "A prompt."),
        **extract_factual_features("It rose to 5%.", "Up to 5%."),
    }
    for prompt in ("", "Discuss 5 ideas."):
        values = {
            **extract_base_features(text, prompt),
            **extract_linguistic_features(text, prompt),
            **extract_factual_features(text, text),
        }
        assert list(values) == list(reference)
        assert all(type(v) is float and math.isfinite(v) for v in values.values())


def test_readability_formulas() -> None:
    # 6 words, 2 sentences, 7 syllables, 21 letters.
    values = readability("The cat sat. Dogs run quickly.")
    assert values["ari"] == pytest.approx(4.71 * 23 / 6 + 0.5 * 3 - 21.43)
    assert values["fkgl"] == pytest.approx(0.39 * 3 + 11.8 * 7 / 6 - 15.59)
    assert values["cli"] == pytest.approx(0.0588 * (100 * 23 / 6) - 0.296 * (100 * 2 / 6) - 15.8)


def test_mtld_and_hdd() -> None:
    # "a a" has TTR 0.5 < 0.72, so every second token closes a factor: 10 tokens, 5 factors.
    assert mtld(["a"] * 10) == pytest.approx(2.0)
    # No repetition: the text length itself.
    assert mtld([str(i) for i in range(50)]) == 50.0
    # One partial factor: TTR 4/5 gives (1 - 0.8) / 0.28 factors in both directions.
    assert mtld(["a", "b", "c", "d", "a"]) == pytest.approx(5 / (0.2 / 0.28))

    assert hdd(["a", "b", "a"]) == pytest.approx(2 / 3)  # shorter than the sample: plain TTR
    # 4 tokens, samples of 2: E[types] = (1 - C(2,2)/C(4,2)) * 2 for two types of two tokens.
    assert hdd(["a", "a", "b", "b"], sample_size=2) == pytest.approx((1 - 1 / 6) * 2 / 2)


def test_diversity_is_less_length_dependent_than_ttr() -> None:
    rng = np.random.default_rng(0)
    vocabulary = np.array([f"w{i}" for i in range(400)])
    weights = 1 / np.arange(1, 401)
    words = rng.choice(vocabulary, 2000, p=weights / weights.sum()).tolist()

    def change(measure) -> float:
        parts = [measure(words[i : i + 250]) for i in range(0, 2000, 250)]
        return abs(measure(words) / np.mean(parts) - 1)

    ttr = change(lambda w: len(set(w)) / len(w))
    assert change(mtld) < 0.15 < ttr
    assert change(hdd) < 0.05


def test_connectives_match_whole_phrases() -> None:
    f = cohesion("Thus prices rose. In  addition, Lathus fell. The authentic thusly word.")
    per_100 = 100 / 11
    assert f["connective_causal"] == pytest.approx(per_100)
    assert f["connective_additive"] == pytest.approx(per_100)
    assert f["connective_categories"] == 2


def test_cohesion_and_syntax() -> None:
    f = cohesion("Cats chase mice. Mice fear cats.\nOverall, dogs sleep.")
    assert f["adjacent_jaccard"] == pytest.approx((2 / 4 + 0) / 2)
    assert f["adjacent_cosine"] == pytest.approx((2 / 3 + 0) / 2)
    assert f["has_overview"] == 1
    assert cohesion("Overall, dogs sleep.\nCats run.")["has_overview"] == 0

    s = syntax_proxies("Glass, which was gradually recycled, fell although paper rose. It fell.")
    assert (s["passive_rate"], s["relative_rate"], s["subordinator_rate"]) == (0.5, 0.5, 0.5)
    assert s["sentence_length_max_min"] == pytest.approx(9 / 2)


# --- Factual grounding -------------------------------------------------------------------------

IMAGE = "In 1990 sales were 20% and 40%; by 2000 they increased to 60%, then stayed stable."


def test_hallucinated_number_flagged() -> None:
    clean = ground("In 1990 it was 20%, then 40%, and it rose to 60% in 2000.", IMAGE)
    assert (clean.precision, clean.recall) == (1.0, 1.0)
    assert clean.missing == []

    wrong = ground("In 1990 it was 20%, then 45%, and it rose to 60% in 2000.", IMAGE)
    assert [m.text for m, ok in wrong.mentions if not ok] == ["45%"]
    assert wrong.precision == wrong.recall == pytest.approx(4 / 5)
    assert [m.text for m in wrong.missing] == ["40%"]
    assert extract_factual_features("Only 45% in 1990.", IMAGE)["fact_unsupported_count"] == 1


def test_repeating_a_figure_does_not_change_precision() -> None:
    assert ground("20%. 20%. 20%. 45%.", IMAGE).precision == pytest.approx(0.5)


def test_kinds_years_and_approximation() -> None:
    assert ground("It was 20 in total.", IMAGE).precision == 0.0  # a count is not a percentage
    assert ground("In 1991 it changed.", IMAGE).precision == 0.0  # years are exact
    assert ground("In about 1991 it changed.", IMAGE).precision == 0.0
    assert ground("It was 58%.", IMAGE).precision == 0.0
    assert ground("It was nearly 58%.", IMAGE).precision == 1.0
    assert ground("It was nearly 50%.", IMAGE).precision == 0.0


def test_undefined_ratios() -> None:
    assert ground("No figures here.", IMAGE).precision is None
    assert ground("It was 20%.", "A map of a park.").recall is None
    empty = ground("", "")
    assert (empty.precision, empty.recall, empty.trend_agreement) == (None, None, None)


def test_trends() -> None:
    assert extract_trends("Sales grew, fell and then remained steady.") == {"up", "down", "flat"}
    assert extract_trends("Rates fluctuated.") == {"fluctuate"}
    assert extract_trends("Two rose gardens and a steady stream of people.") == set()
    assert ground("It climbed.", IMAGE).trend_agreement == pytest.approx(1 / 2)


def test_factual_features_are_neutral_without_an_image() -> None:
    assert extract_factual_features("It rose to 20%.", "") == dict.fromkeys(FACTUAL_FEATURES, 0.0)
    described = extract_factual_features("It rose.", "A map of a park.")
    assert (described["fact_has_image_desc"], described["fact_has_numbers"]) == (1.0, 0.0)
    assert extract_factual_features("From 1990 on.", IMAGE)["fact_year_coverage"] == 0.5


# --- Selection ---------------------------------------------------------------------------------


@pytest.fixture
def table() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    frame = pd.DataFrame(rng.normal(size=(200, 3)), columns=["a", "b", "c"])
    frame["a_copy"] = 3 * frame["a"] + 1
    frame["constant"] = 2.0
    frame["empty"] = np.nan
    frame.loc[:9, "b"] = np.nan
    frame.loc[0, "c"] = np.inf
    return frame


def test_selector_ignores_validation(table) -> None:
    train, valid = table[:150], table[150:].copy()
    selector = FoldSafeSelector().fit(train)
    state = copy.deepcopy({k: v for k, v in vars(selector).items() if k.endswith("_")})
    before = selector.transform(train)

    valid["b"] = np.nan
    valid["c"] = 1e9
    out = selector.transform(valid)
    assert list(out) == ["a", "b", "c"]
    # Missing and extreme validation values are replaced by training statistics.
    assert out["b"].unique().tolist() == [train["b"].median()]
    top = train["c"].replace(np.inf, np.nan).fillna(selector.medians_["c"]).quantile(0.995)
    assert out["c"].unique() == pytest.approx([top])

    for name, value in state.items():
        np.testing.assert_array_equal(getattr(selector, name), value)
    pd.testing.assert_frame_equal(selector.transform(train), before)
    # Rows are transformed independently of each other.
    pd.testing.assert_frame_equal(selector.transform(valid[:1]), out[:1])


def test_selector_drops_the_later_correlated_column(table) -> None:
    assert FoldSafeSelector().fit(table).columns_ == ["a", "b", "c"]
    reordered = table[["a_copy", "a", "b", "c"]]
    assert FoldSafeSelector().fit(reordered).columns_ == ["a_copy", "b", "c"]
    assert np.isfinite(FoldSafeSelector().fit_transform(table)).all(axis=None)


def test_selector_errors(table) -> None:
    with pytest.raises(NotFittedError):
        FoldSafeSelector().transform(table)
    fitted = FoldSafeSelector().fit(table)
    with pytest.raises(ValueError, match="missing feature"):
        fitted.transform(table.drop(columns="b"))
    with pytest.raises(ValueError, match="varies"):
        FoldSafeSelector().fit(table[["constant", "empty"]])
    assert clone(FoldSafeSelector(collinearity_threshold=0.5)).collinearity_threshold == 0.5


# --- Assembly ----------------------------------------------------------------------------------


def test_build_features(tiny_csv, repo_root) -> None:
    frame = load_dataset(tiny_csv).frame
    frame.index = frame.index[::-1]
    baseline = load_config(repo_root / "configs" / "baseline_v1.yaml").features
    upgraded = load_config(repo_root / "configs" / "base.yaml").features
    neural = np.linspace(5, 7, len(frame))

    assert build_features(frame, baseline).shape == (20, 22 + 145)
    full = build_features(frame, baseline, neural)
    assert full.shape == (20, 22 + 1 + 176)
    assert full["deberta_pred"].tolist() == neural.tolist()

    v2 = build_features(frame, upgraded, neural)
    assert v2.index.equals(frame.index) and v2.columns.is_unique
    assert np.isfinite(v2).all(axis=None)
    pd.testing.assert_frame_equal(build_features(frame[5:6], upgraded, neural[5:6]), v2[5:6])


def test_sample_essays(sample_csv, repo_root) -> None:
    frame = load_dataset(sample_csv).frame
    features = build_features(frame, load_config(repo_root / "configs" / "base.yaml").features)
    assert np.isfinite(features).all(axis=None)
    assert features["word_count"].between(170, 239).all()
    assert (features["smog"] > 3.1291).all()
    # ID 2 is the essay whose figures do not match its image description.
    assert features["fact_precision"].idxmin() == 2
    assert features["fact_unsupported_count"].idxmax() == 2
