"""Phase 1 tests: artifact I/O, ingestion, deduplication, folds and the data audit."""

import json

import numpy as np
import pandas as pd
import pytest

from scripts.audit_data import main as audit_main
from veriscore.calibration.rounding import round_half_up_band
from veriscore.config import load_config
from veriscore.data.audit import audit_dataset, render_markdown, rounding_check
from veriscore.data.ingest import (
    CANONICAL_COLUMNS,
    DataValidationError,
    find_duplicates,
    infer_task_type,
    load_dataset,
    normalize_columns,
    prepare_frame,
    read_csv,
)
from veriscore.data.splits import (
    FoldMismatchError,
    cluster_prompts,
    folds_path,
    load_or_create_folds,
    make_folds,
    merge_rare_classes,
)
from veriscore.features.factual import extract_numbers
from veriscore.utils.io import load_parquet, row_id_hash, save_json, save_parquet


def write_csv(frame, path):
    frame.to_csv(path, index=False)
    return path


def words(prefix: str, count: int) -> list[str]:
    return [f"{prefix}{i}" for i in range(count)]


@pytest.fixture
def dataset(tiny_csv):
    return load_dataset(tiny_csv)


# --- I/O ---------------------------------------------------------------------------------------


def test_row_id_hash_ignores_order_and_rejects_ambiguity() -> None:
    assert row_id_hash(["b", "a"]) == row_id_hash(["a", "b"])
    assert row_id_hash(["a", "b"]) != row_id_hash(["a", "c"])
    with pytest.raises(ValueError, match="unique"):
        row_id_hash(["a", "a"])
    with pytest.raises(ValueError, match="newline"):
        row_id_hash(["a\nb", "c"])


def test_save_json_rejects_nan_and_keeps_the_old_file(tmp_path) -> None:
    path = tmp_path / "new" / "x.json"
    save_json({"band": np.float64(6.5), "text": "caf\u00e9"}, path)
    with pytest.raises(ValueError):
        save_json({"band": float("nan")}, path)
    assert json.loads(path.read_text(encoding="utf-8")) == {"band": 6.5, "text": "caf\u00e9"}
    assert [p.name for p in path.parent.iterdir()] == ["x.json"]


def test_failed_parquet_write_leaves_the_original(tmp_path, monkeypatch) -> None:
    path = tmp_path / "x.parquet"
    save_parquet(pd.DataFrame({"a": [1]}), path)

    def explode(self, target, **kwargs):
        target.write_bytes(b"partial")
        raise OSError("disk full")

    monkeypatch.setattr(pd.DataFrame, "to_parquet", explode)
    with pytest.raises(OSError, match="disk full"):
        save_parquet(pd.DataFrame({"a": [2]}), path)
    assert load_parquet(path)["a"].tolist() == [1]
    assert [p.name for p in tmp_path.iterdir()] == ["x.parquet"]


def test_load_parquet_missing_file(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="artifact not found"):
        load_parquet(tmp_path / "none.parquet")


# --- Ingestion ---------------------------------------------------------------------------------


def test_columns_normalized() -> None:
    raw = pd.DataFrame(columns=[" Essay ID", "Question", "Image  Description", "TEXT", "Band"])
    expected = ["id", "prompt", "image_description", "essay", "overall"]
    assert list(normalize_columns(raw)) == expected
    with pytest.raises(ValueError, match="collide"):
        normalize_columns(pd.DataFrame(columns=["Essay", "essay "]))
    with pytest.raises(ValueError, match="collide"):
        normalize_columns(pd.DataFrame(columns=["overall", "Score"]))


def test_id_fallback(tiny_frame, tmp_path) -> None:
    path = write_csv(tiny_frame.drop(columns="ID"), tmp_path / "no_id.csv")
    frame = load_dataset(path).frame
    assert frame["id"].tolist() == [str(i) for i in range(20)]
    assert tuple(frame.columns) == CANONICAL_COLUMNS


def test_ids_are_kept_as_text(tiny_frame, tmp_path) -> None:
    tiny_frame["ID"] = [f"{i:03d}" for i in range(20)]
    frame = load_dataset(write_csv(tiny_frame, tmp_path / "x.csv")).frame
    assert frame["id"].tolist()[:2] == ["000", "001"]


def test_rubric_mode_detection(tiny_frame, tiny_csv, tmp_path) -> None:
    assert load_dataset(tiny_csv).mode == "full_rubric"

    no_rubric = load_dataset(
        write_csv(tiny_frame.drop(columns=["TR", "CC", "LR", "GRA"]), tmp_path / "a.csv")
    )
    assert no_rubric.mode == "overall_only"
    assert no_rubric.frame[["tr", "cc", "lr", "gra"]].isna().all(axis=None)

    sparse = tiny_frame.copy()
    sparse.loc[2:, "GRA"] = np.nan
    loaded = load_dataset(write_csv(sparse, tmp_path / "b.csv"))
    assert loaded.mode == "overall_only"
    assert loaded.frame["gra"].notna().sum() == 2


@pytest.mark.parametrize("bad", ["6.25", "0.5", "9.5", "six", "6,5", "inf", ""])
def test_invalid_band_rejected(tiny_frame, tmp_path, bad) -> None:
    tiny_frame["Overall"] = tiny_frame["Overall"].astype(str)
    tiny_frame.loc[3, "Overall"] = bad
    with pytest.raises(DataValidationError) as caught:
        load_dataset(write_csv(tiny_frame, tmp_path / "bad.csv"))
    assert [(i.row, i.id, i.column) for i in caught.value.issues] == [(3, "s03", "overall")]


def test_every_problem_is_reported_at_once(tiny_frame, tmp_path) -> None:
    tiny_frame.loc[0, "essay"] = "  "
    tiny_frame.loc[1, "TR"] = 6.3
    tiny_frame.loc[4, "ID"] = "s05"
    with pytest.raises(DataValidationError) as caught:
        load_dataset(write_csv(tiny_frame, tmp_path / "bad.csv"))
    assert {(i.row, i.column, i.code) for i in caught.value.issues} == {
        (0, "essay", "missing"),
        (1, "tr", "invalid_band"),
        (4, "id", "duplicate_id"),
        (5, "id", "duplicate_id"),
    }


def test_missing_column_and_wrong_encoding(tiny_frame, tmp_path) -> None:
    with pytest.raises(ValueError, match="missing required column"):
        load_dataset(write_csv(tiny_frame.drop(columns="essay"), tmp_path / "a.csv"))
    latin = tmp_path / "latin.csv"
    latin.write_bytes("prompt,essay,overall\np,caf\u00e9,6\n".encode("latin-1"))
    with pytest.raises(ValueError, match="UTF-8"):
        load_dataset(latin)


def test_unlabeled_test_file_keeps_every_row(tiny_frame, tmp_path) -> None:
    tiny_frame["essay"] = "The same essay in every single row."
    path = write_csv(tiny_frame[["ID", "prompt", "essay"]], tmp_path / "test.csv")
    data = load_dataset(path, require_target=False, near_duplicate_threshold=None)
    assert len(data.frame) == 20
    assert data.frame["overall"].isna().all()


def test_several_files_get_unique_ids(tiny_frame, tmp_path) -> None:
    first = write_csv(tiny_frame[:10].assign(ID=range(10)), tmp_path / "public.csv")
    second = write_csv(tiny_frame[10:].assign(ID=range(10)), tmp_path / "private.csv")
    ids = load_dataset([first, second]).frame["id"].tolist()
    assert len(set(ids)) == 20
    assert ids[0] == "public:0" and ids[-1] == "private:9"


@pytest.mark.parametrize(
    ("prompt", "image", "expected"),
    [
        ("Discuss both views.", "A bar chart.", "task1"),
        ("The charts below show the languages students speak.", "", "task1"),
        ("The graph shows recycling rates. Summarise the information.", "", "task1"),
        ("The diagram below gives information about olive oil.", "", "task1"),
        ("The plans below show a public park in 1920.", "", "task1"),
        ("Some people think the process of globalisation gives us more choice.", "", "task2"),
        ("Families no longer eat at the same table. Is this a positive change?", "", "task2"),
        ("Governments should make plans to protect old buildings. Do you agree?", "", "task2"),
    ],
)
def test_task_type_inference(prompt, image, expected) -> None:
    assert infer_task_type(prompt, image) == expected


def test_explicit_task_type_wins_over_inference(tiny_frame, tmp_path) -> None:
    tiny_frame["Task Type"] = ["Task 2", "", *["task1"] * 18]
    frame = load_dataset(write_csv(tiny_frame, tmp_path / "x.csv")).frame
    assert frame["task_type"].tolist()[:2] == ["task2", "task2"]


# --- Deduplication -----------------------------------------------------------------------------


def essays_frame(essays, overall) -> pd.DataFrame:
    return pd.DataFrame({"id": words("e", len(essays)), "essay": essays, "overall": overall})


def test_duplicates_exact_near_and_label_conflict() -> None:
    base = words("w", 100)
    edited = [*base[:50], "changed", *base[51:]]  # 3 of 98 shingles differ: J = 95/101
    frame = essays_frame(
        [" ".join(base), " ".join(base).upper() + "!", " ".join(edited), " ".join(words("z", 90))],
        [6.0, 6.0, 7.0, 6.0],
    )
    exact, near = find_duplicates(frame, threshold=0.85)
    assert (exact.dropped_id, exact.kept_id, exact.kind) == ("e1", "e0", "exact")
    assert not exact.label_conflict
    assert (near.dropped_id, near.kept_id, near.kind) == ("e2", "e0", "near")
    assert near.similarity == pytest.approx(95 / 101, abs=1e-4)
    assert near.label_conflict
    assert len(find_duplicates(frame, threshold=0.95)) == 1


def test_dedup_does_not_collapse_chains() -> None:
    # Windows shifted by 5 words: neighbours have J = 93/103, the two ends 88/108.
    pool = words("w", 110)
    frame = essays_frame([" ".join(pool[s : s + 100]) for s in (0, 5, 10)], [6.0, 6.0, 6.0])
    assert [p.dropped_id for p in find_duplicates(frame, threshold=0.85)] == ["e1"]


def test_dedup_is_independent_of_chunk_size(dataset) -> None:
    frame = pd.concat([dataset.frame, dataset.frame.assign(id=lambda f: f["id"] + "x")])
    full = find_duplicates(frame)
    assert len(full) == 20
    assert find_duplicates(frame, chunk_size=3) == full


def test_load_dataset_drops_duplicates_before_any_split(tiny_frame, tmp_path) -> None:
    tiny_frame.loc[7, "essay"] = tiny_frame.loc[2, "essay"]
    data = load_dataset(write_csv(tiny_frame, tmp_path / "x.csv"))
    assert [p.dropped_id for p in data.duplicates] == ["s07"]
    assert "s07" not in set(data.frame["id"])
    assert data.frame.index.equals(pd.RangeIndex(19))


# --- Folds -------------------------------------------------------------------------------------


def test_merge_rare_classes() -> None:
    bands = np.array([4.0] + [6.0] * 6 + [6.5] * 5 + [9.0] * 2)
    before = bands.copy()
    labels = merge_rare_classes(bands, min_count=5)
    assert labels.tolist() == [0] * 7 + [1] * 7
    np.testing.assert_array_equal(bands, before)
    # Five singletons, as in the sample file, end up in one class.
    assert set(merge_rare_classes(np.array([6.5, 9.0, 8.0, 8.5, 7.0]), 5).tolist()) == {0}


def test_cluster_prompts() -> None:
    long = "Some people believe that unpaid community service should be compulsory in schools"
    prompts = pd.Series([f"{long}.", f"  {long.upper()} !", f"{long}s.", "Discuss space travel."])
    labels = cluster_prompts(prompts, threshold=0.9)
    assert labels[0] == labels[1] == labels[2] != labels[3]
    np.testing.assert_array_equal(cluster_prompts(prompts[::-1], 0.9), labels[::-1])
    np.testing.assert_array_equal(cluster_prompts(prompts, 0.9, chunk_size=1), labels)


@pytest.mark.parametrize("track", ["A", "B"])
def test_folds_partition_rows_and_ignore_row_order(dataset, track) -> None:
    folds = make_folds(dataset.frame, track, n_splits=3)
    assert folds["id"].tolist() == dataset.frame["id"].tolist()
    assert set(folds["fold"]) == {0, 1, 2}
    shuffled = make_folds(dataset.frame.sample(frac=1, random_state=1), track, n_splits=3)
    pd.testing.assert_frame_equal(shuffled.sort_values("id", ignore_index=True), folds)


def test_track_b_no_prompt_overlap(dataset) -> None:
    folds = make_folds(dataset.frame, "B", n_splits=5)
    assert folds.groupby("group")["fold"].nunique().max() == 1
    merged = folds.merge(dataset.frame[["id", "prompt"]], on="id")
    assert merged.groupby("prompt")["fold"].nunique().max() == 1


def test_track_b_needs_enough_prompts(dataset) -> None:
    frame = dataset.frame.assign(prompt="One prompt for everyone.")
    with pytest.raises(ValueError, match="prompt clusters"):
        make_folds(frame, "B", n_splits=2)
    make_folds(frame, "A", n_splits=2)


def test_folds_are_reused_and_aligned(dataset, tmp_path) -> None:
    created = load_or_create_folds(dataset.frame, "A", tmp_path, n_splits=3)
    path = folds_path(tmp_path, "A")
    written = path.read_bytes()
    shuffled = dataset.frame.sample(frac=1, random_state=0)
    reused = load_or_create_folds(shuffled, "A", tmp_path, n_splits=3)
    assert reused["id"].tolist() == shuffled["id"].tolist()
    assert path.read_bytes() == written
    pd.testing.assert_frame_equal(reused.sort_values("id", ignore_index=True), created)


def test_folds_hash_mismatch_raises(dataset, tmp_path) -> None:
    load_or_create_folds(dataset.frame, "A", tmp_path, n_splits=3)
    written = folds_path(tmp_path, "A").read_bytes()
    changed = dataset.frame.assign(id=["other", *dataset.frame["id"][1:]])
    with pytest.raises(FoldMismatchError, match="row IDs"):
        load_or_create_folds(changed, "A", tmp_path, n_splits=3)
    with pytest.raises(FoldMismatchError, match="row IDs"):
        load_or_create_folds(dataset.frame[:-1], "A", tmp_path, n_splits=3)
    with pytest.raises(FoldMismatchError, match="settings"):
        load_or_create_folds(dataset.frame, "A", tmp_path, n_splits=4)
    # Same row-index IDs, different file: the ID hash alone would accept this.
    other = dataset.frame.assign(prompt=dataset.frame["prompt"][::-1].to_numpy())
    with pytest.raises(FoldMismatchError, match="prompts or labels"):
        load_or_create_folds(other, "A", tmp_path, n_splits=3)
    assert folds_path(tmp_path, "A").read_bytes() == written


# --- Audit -------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("rose from 10% to 12.5 per cent", [(10, "percentage"), (12.5, "percentage")]),
        ("1,250 cars and 3 million people", [(1250, "number"), (3e6, "number")]),
        ("1982-2010, and in the 1990s", [(1982, "year"), (2010, "year"), (1990, "year")]),
        ("twenty-five percent of seven", [(25, "percentage"), (7, "number")]),
        ("no one came 1st in the 21st century", []),
        ("", []),
    ],
)
def test_extract_numbers(text, expected) -> None:
    mentions = extract_numbers(text)
    assert [(m.value, m.kind) for m in mentions] == expected
    assert all(text[m.start : m.end] == m.text for m in mentions)


def test_rounding_check_separates_the_rules() -> None:
    np.testing.assert_array_equal(
        round_half_up_band(np.array([6.25, 6.75, 6.2, 0.0, 9.4])), [6.5, 7.0, 6.0, 1.0, 9.0]
    )
    frame = pd.DataFrame(
        {
            "id": ["tie", "wrong"],
            "overall": [6.5, 5.0],
            "tr": [6.0, 7.0], "cc": [6.0, 7.0], "lr": [6.0, 7.0], "gra": [7.0, 7.0],
        }
    )
    check = rounding_check(frame)
    assert check["agreement"] == {"half_up": 1, "half_even": 0, "half_down": 0}
    assert check["ties_at_25"] == 1
    assert check["half_up_mismatches"] == [{"id": "wrong", "overall": 5.0, "expected": 7.0}]


def test_audit_reports_bad_rows_instead_of_raising(tiny_frame, tmp_path) -> None:
    tiny_frame.loc[0, "essay"] = ""
    tiny_frame.loc[1, "essay"] = "A caf\ufffd opened."
    tiny_frame.loc[2, "Overall"] = 9.7
    tiny_frame.loc[5, "essay"] = tiny_frame.loc[3, "essay"]
    report = audit_dataset(prepare_frame(read_csv(write_csv(tiny_frame, tmp_path / "x.csv"))))
    assert report["status"] == "fail"
    assert [(i["id"], i["column"]) for i in report["invalid_values"]] == [
        ("s00", "essay"), ("s02", "overall"),
    ]
    assert report["replacement_character_ids"] == {"essay": ["s01"]}
    assert report["duplicates"]["exact"] == 1
    json.dumps(report, allow_nan=False)
    assert "FAIL" in render_markdown(report)


def test_audit_cli_data_override(tiny_frame, tmp_path, repo_root) -> None:
    config = tmp_path / "c.yaml"
    config.write_text(
        f"extends: {(repo_root / 'configs' / 'base.yaml').as_posix()}\n"
        f"data:\n  csv_path: missing.csv\n  artifacts_dir: {(tmp_path / 'out').as_posix()}\n",
        encoding="utf-8",
    )
    good = write_csv(tiny_frame, tmp_path / "good.csv")
    assert audit_main(["--config", str(config), "--data", str(good)]) == 0
    report = json.loads((tmp_path / "out" / "data_audit.json").read_text(encoding="utf-8"))
    assert report["source"][0]["file"] == "good.csv"
    assert report["small_sample"] is True  # a valid format, but far too few essays
    markdown = (tmp_path / "out" / "data_audit.md").read_text(encoding="utf-8")
    assert "Too few essays to train on: 20" in markdown
    report["small_sample"] = False
    assert "Too few essays" not in render_markdown(report)
    with pytest.raises(FileNotFoundError):
        audit_main(["--config", str(config)])

    tiny_frame.loc[0, "Overall"] = 12
    bad = write_csv(tiny_frame, tmp_path / "bad.csv")
    assert audit_main(["--config", str(config), "--data", str(bad)]) == 1


def test_sample_file_meets_the_acceptance_criteria(sample_csv, tmp_path) -> None:
    data = load_dataset(sample_csv)
    assert data.mode == "full_rubric"
    assert data.frame["overall"].tolist() == [6.5, 9.0, 8.0, 8.5, 7.0]
    assert set(data.frame["task_type"]) == {"task1"}

    report = audit_dataset(prepare_frame(read_csv(sample_csv)))
    assert report["task1_numeric"]["flagged_ids"] == ["2"]
    assert report["rounding"]["agreement"]["half_up"] == 5

    for track in ("A", "B"):  # five rows, five prompts, five bands: the smoke configuration
        folds = load_or_create_folds(data.frame, track, tmp_path, n_splits=2)
        assert set(folds["fold"]) == {0, 1}


def test_all_configs_load(repo_root) -> None:
    paths = sorted((repo_root / "configs").glob("*.yaml"))
    assert len(paths) == 8
    for path in paths:
        assert load_config(path).name == path.stem
