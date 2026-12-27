"""Phase 3 tests: the lexical diagnostic floor."""

import numpy as np
import pandas as pd
import pytest

from veriscore.data.ingest import load_dataset
from veriscore.data.splits import make_folds
from veriscore.models.tfidf_baseline import BM25Vectorizer, tfidf_ridge_oof


def test_bm25_matches_the_formula() -> None:
    texts = ["cat cat dog", "dog", "fish bird bird bird"]
    model = BM25Vectorizer(k1=1.5, b=0.75).fit(texts)
    matrix = model.transform(texts).toarray()
    cat = model.vectorizer_.vocabulary_["cat"]
    average = 8 / 3
    idf = np.log(1 + (3 - 1 + 0.5) / 1.5)
    expected = idf * 2 * 2.5 / (2 + 1.5 * (0.25 + 0.75 * 3 / average))
    assert matrix[0, cat] == pytest.approx(expected)
    assert matrix[1, cat] == 0
    # Unknown words lengthen the document and lower the weight of known ones.
    assert model.transform(["cat zebra zebra"]).toarray()[0, cat] < model.transform(
        ["cat"]
    ).toarray()[0, cat]


@pytest.fixture
def learnable() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    rows = []
    for i in range(60):
        good = i % 2 == 0
        words = rng.choice(["sophisticated", "nuanced"] if good else ["bad", "simple"], 20)
        filler = rng.choice([f"w{j}" for j in range(50)], 40)
        rows.append(
            {
                "id": f"r{i:02d}", "prompt": f"Topic number {i % 10} {'abcdefghij'[i % 10] * 9}",
                "essay": " ".join([*words, *filler]), "overall": 8.0 if good else 5.0,
            }
        )
    return pd.DataFrame(rows)


def test_oof_learns_and_is_deterministic(learnable) -> None:
    folds = make_folds(learnable, "A", n_splits=3)
    predictions = tfidf_ridge_oof(learnable, folds)
    errors = np.abs(predictions - learnable["overall"])
    assert errors.mean() < 0.5  # predicting the mean gives 1.5
    np.testing.assert_array_equal(predictions, tfidf_ridge_oof(learnable, folds))


def test_oof_never_uses_the_scored_fold(learnable) -> None:
    folds = make_folds(learnable, "A", n_splits=3)
    held_out = (folds["fold"] == 0).to_numpy()
    before = tfidf_ridge_oof(learnable, folds)
    corrupted = learnable.copy()
    corrupted.loc[held_out, "overall"] = 1.0
    after = tfidf_ridge_oof(corrupted, folds)
    np.testing.assert_array_equal(after[held_out], before[held_out])
    assert not np.array_equal(after[~held_out], before[~held_out])


def test_misaligned_folds_are_rejected(learnable) -> None:
    folds = make_folds(learnable, "A", n_splits=3)
    with pytest.raises(ValueError, match="aligned"):
        tfidf_ridge_oof(learnable, folds[::-1])


def test_runs_on_the_sample(sample_csv) -> None:
    frame = load_dataset(sample_csv).frame
    predictions = tfidf_ridge_oof(frame, make_folds(frame, "B", n_splits=2))
    assert ((predictions >= 1) & (predictions <= 9)).all()
