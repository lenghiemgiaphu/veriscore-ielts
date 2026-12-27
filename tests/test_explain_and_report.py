"""Phase 5 tests: contributions, token attribution, tips, reports, ablations and figures."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import ModernBertConfig, PreTrainedTokenizerFast

from scripts import export_plots, run_ablations
from veriscore import pipeline
from veriscore.config import load_config
from veriscore.data.ingest import Dataset
from veriscore.data.splits import make_folds
from veriscore.evaluation import explain, report
from veriscore.evaluation.metrics import threshold_ece
from veriscore.models.losses import TARGETS, expected_band
from veriscore.models.neural import _load_backbone
from veriscore.models.tabular import fit_oof, prepare_folds
from veriscore.models.train_neural import load_checkpoint, predict, train_fold

SMOKE = Path(__file__).resolve().parents[1] / "configs" / "smoke_cpu.yaml"
LEARNERS = [
    "xgboost_mae", "xgboost_quantile", "lightgbm_mae", "lightgbm_quantile", "catboost_mae",
    "ridge", "elasticnet",
]


@pytest.fixture(scope="module")
def smoke():
    config = load_config(SMOKE)
    config.cv.n_splits = 3
    config.tabular.n_estimators = 15
    config.tabular.learning_rate = 0.1
    config.evaluation.bootstrap_samples = 50
    return config


@pytest.fixture(scope="module")
def prepared(smoke):
    rng = np.random.default_rng(0)
    x = pd.DataFrame(rng.normal(size=(90, 4)), columns=list("abcd"))
    y = np.clip(np.round(2 * (6.5 + x["a"] - 0.5 * x["b"])) / 2, 4, 9).to_numpy()
    frame = pd.DataFrame(
        {"id": [f"r{i}" for i in range(90)], "prompt": "Same prompt?", "overall": y}
    )
    folds = make_folds(frame, "A", n_splits=3)
    return prepare_folds(x, y, folds, smoke, "A"), y


# --- Contributions -----------------------------------------------------------------------------


@pytest.mark.parametrize("name", LEARNERS)
def test_contributions_add_up_to_the_score(prepared, smoke, name) -> None:
    parts, y = prepared
    part, model = parts[0], fit_oof(name, parts, y, smoke).models[0]
    result = explain.fold_contributions({name: model}, np.ones(1), [name], part.x_valid)
    expected = np.asarray(model.model.predict(part.x_valid.to_numpy()))
    expected = expected[:, 1] if expected.ndim == 2 else expected  # before quantiles are sorted
    total = result.baseline + result.values.sum(axis=1)
    np.testing.assert_allclose(total, expected, atol=1e-4)
    assert result.explained_weight == 1
    assert list(result.values.columns) == list(part.x_valid.columns)
    if name in explain._TREE_MODELS:
        pd.testing.assert_frame_equal(explain.tree_shap(model, part.x_valid), result.values)
    else:
        with pytest.raises(ValueError, match="boosted-tree"):
            explain.tree_shap(model, part.x_valid)


def test_blend_reports_what_it_leaves_out(prepared, smoke) -> None:
    parts, y = prepared
    models = {
        name: fit_oof(name, parts, y, smoke).models[0]
        for name in ("ridge", "lightgbm_mae", "lightgbm_multiclass")
    }
    names = [*models, "neural:run"]
    weights = np.array([0.4, 0.2, 0.1, 0.3])
    x = parts[0].x_valid
    result = explain.fold_contributions(models, weights, names, x)
    assert result.explained_weight == pytest.approx(0.6)
    blend = 0.4 * models["ridge"].predict(x) + 0.2 * models["lightgbm_mae"].predict(x)
    np.testing.assert_allclose(result.baseline + result.values.sum(axis=1), blend, atol=0.02)
    with pytest.raises(ValueError, match="lengths"):
        explain.fold_contributions(models, weights[:2], names, x)
    with pytest.raises(ValueError, match="columns"):
        explain.fold_contributions(models, weights, names, x.iloc[:, ::-1])


def test_quantile_choice_follows_the_blend(prepared, smoke) -> None:
    parts, y = prepared
    name = "xgboost_quantile"
    model = fit_oof(name, parts, y, smoke).models[0]
    x = parts[0].x_valid
    result = explain.fold_contributions({name: model}, np.ones(1), [name], x, [0.5, 0.8, 0.95])
    raw = model.model.predict(x.to_numpy())[:, 0]
    np.testing.assert_allclose(result.baseline + result.values.sum(axis=1), raw, atol=1e-4)


def test_global_importance() -> None:
    first = explain.Contributions(pd.DataFrame({"a": [1.0, -3.0], "b": [0.5, 0.5]}), np.ones(2), 1)
    second = explain.Contributions(pd.DataFrame({"b": [2.0, -2.0]}), np.ones(2), 1)
    table = explain.global_importance([first, second])
    assert table["feature"].tolist() == ["b", "a"]
    np.testing.assert_allclose(table["mean_abs_contribution"], [5 / 4, 4 / 4])
    with pytest.raises(ValueError, match="no rows"):
        explain.global_importance([])


# --- Token attribution -------------------------------------------------------------------------


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory, smoke):
    """A tiny random backbone trained for one epoch, with a word-level tokenizer."""
    special = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
    words = ["PROMPT", "IMAGE", "ESSAY", ":", ".", *(f"w{i}" for i in range(30))]
    raw = Tokenizer(
        models.WordLevel({t: i for i, t in enumerate(special + words)}, unk_token="[UNK]")
    )
    raw.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=raw, pad_token="[PAD]", unk_token="[UNK]", cls_token="[CLS]",
        sep_token="[SEP]", mask_token="[MASK]",
    )
    torch.manual_seed(0)
    architecture = ModernBertConfig(
        vocab_size=len(special + words), hidden_size=16, num_hidden_layers=2,
        num_attention_heads=2, intermediate_size=24, max_position_embeddings=128, pad_token_id=0,
        cls_token_id=2, sep_token_id=3,
    )
    folder = tmp_path_factory.mktemp("backbone")
    _load_backbone("", architecture).save_pretrained(folder)
    tokenizer.save_pretrained(folder)
    config = smoke.model_copy(deep=True)
    config.neural.backbone = str(folder)
    config.neural.max_length = 32
    config.neural.epochs = 1
    config.neural.head_lr = 0.05
    frame = pd.DataFrame(
        [
            {
                "id": f"r{i}", "prompt": "w1 w2", "image_description": "",
                "essay": f"w{i % 20} w{i % 7} w5", **dict.fromkeys(TARGETS, 5.0 + i % 4),
            }
            for i in range(16)
        ]
    )
    path = train_fold(frame[:12], frame[12:], config, 0, tmp_path_factory.mktemp("run"))
    return path, config


def test_token_attributions_are_complete(checkpoint) -> None:
    path, config = checkpoint
    essay = "  w3 w4 [SEP] w9.\nw12"
    row = pd.Series({"prompt": "w1 w2", "image_description": "w20", "essay": essay})
    result = explain.token_attributions(path, row, config, steps=64)
    assert [token for token, *_ in result] == ["w3", "w4", "w9", ".", "w12"]
    assert all(essay[start:end] == token for token, _, start, end in result)

    model, tokenizer, manifest = load_checkpoint(path)
    ids, spans = explain._essay_tokens(tokenizer, "w1 w2", "w20", essay, 32)
    masked = list(ids)
    for position, _, _ in spans:
        masked[position] = tokenizer.mask_token_id
    batch = torch.tensor([ids, masked])
    with torch.no_grad():
        overall = expected_band(model(batch, torch.ones_like(batch))[:, 0], "cumulative")
    difference = float(overall[0] - overall[1])
    assert abs(difference) > 1e-4
    assert sum(score for _, score, *_ in result) == pytest.approx(difference, abs=1e-3)
    frame = pd.DataFrame([row])
    assert predict(path, frame, config).bands[0, 0] == pytest.approx(float(overall[0]), abs=1e-4)


def test_token_attributions_respect_truncation(checkpoint) -> None:
    path, config = checkpoint
    essay = " ".join(f"w{i % 30}" for i in range(80))
    row = pd.Series({"prompt": "w1", "essay": essay})  # no image column
    result = explain.token_attributions(path, row, config, steps=2)
    assert 20 < len(result) < 32
    assert [token for token, *_ in result] == essay.split()[: len(result)]
    with pytest.raises(ValueError, match="steps"):
        explain.token_attributions(path, row, config, steps=0)


# --- Tips and calibration ----------------------------------------------------------------------


def test_tips_follow_features_and_rubric() -> None:
    features = {
        "word_count": 180, "fact_has_image_desc": 0, "paragraph_count": 1, "lex_mtld": 40,
        "err_repeated": 2, "err_double_space": 1, "avg_sent_len": 35,
        "syn_subordinator_rate": 0.0, "syn_relative_rate": 0.1,
    }
    tips = explain.bottleneck_tips(None, features)
    assert len(tips) == 5
    assert "180 words" in tips[0] and "Paragraph count: 1" in tips[1] and "MTLD 40" in tips[2]
    assert "slips found: 3" in tips[3]
    weakest = explain.bottleneck_tips({"tr": 7, "cc": 6, "lr": 6.5, "gra": 5}, features)
    assert "slips" in weakest[0] and "Paragraph" in weakest[3]
    assert not any("+0.5" in tip or "guarantee" in tip for tip in tips + weakest)

    task1 = {"word_count": 180, "fact_has_image_desc": 1, "fact_has_numbers": 1,
             "fact_precision": 0.27, "fact_recall": 0.6}
    assert explain.bottleneck_tips(None, task1) == [
        "Only 27% of the figures in the essay match the image description. Check the others "
        "against it."
    ]
    assert explain.bottleneck_tips(None, {}) == []


def test_calibration_table_matches_the_ece() -> None:
    rng = np.random.default_rng(0)
    y = 1 + 0.5 * rng.integers(0, 17, 40)
    probabilities = rng.uniform(0, 0.8, (40, 16))
    probabilities[3] = np.nan
    table = explain.calibration_table(probabilities, y, 10)
    assert table["n"].sum() == 39 * 16
    assert len(table) == 8  # empty bins are left out
    assert table["mean_predicted"].between(table["bin_lower"], table["bin_upper"]).all()
    gaps = (table["observed"] - table["mean_predicted"]).abs()
    ece = (table["n"] * gaps).sum() / table["n"].sum()
    assert ece == pytest.approx(threshold_ece(probabilities, y, 10))
    assert explain.calibration_table(np.full((2, 16), np.nan), y[:2]).empty


# --- Runs, reports, ablations and figures ------------------------------------------------------


@pytest.fixture(scope="module")
def study(tmp_path_factory, smoke):
    """A tabular study on 24 synthetic rows with real files on disk."""
    rng = np.random.default_rng(0)
    rows = []
    for i in range(24):
        band = 5.0 + 0.5 * (i % 6)
        words = rng.integers(0, 40 * (i % 6 + 1), int(30 * band))
        rows.append(
            {
                "id": f"r{i}", "prompt": f"Question about topic{'abcdefgh'[i % 8] * 6}?",
                "image_description": "", "task_type": "task2",
                "essay": " ".join(f"word{w}" for w in words) + ".",
                **dict.fromkeys(TARGETS, band),
            }
        )
    config = smoke.model_copy(deep=True)
    config.name = "base_run"
    config.data.artifacts_dir = tmp_path_factory.mktemp("study")
    config.cv.n_splits = 2
    config.features.factual = False  # equals the no_factual variant, which is then left out
    config.tabular.models = ["ridge"]
    config.tabular.n_estimators = 5
    data = Dataset(pd.DataFrame(rows), "full_rubric")
    return run_ablations.run_study(data, config, "tabular"), config, data


def test_bundle_contributions(study) -> None:
    _, config, data = study
    bundle = pipeline.load_bundle(config.data.artifacts_dir, "base_run", "A")
    frame = data.frame.iloc[[3, 8]]
    result = explain.explain_bundle(bundle, frame)
    assert result.explained_weight == 1
    np.testing.assert_allclose(
        result.baseline + result.values.sum(axis=1), bundle.score(frame).raw, atol=1e-6
    )
    with pytest.raises(ValueError, match="neural runs"):
        explain.explain_bundle(bundle, frame, {"other": []})


def test_study_compares_every_variant_with_the_base(study) -> None:
    result, config, _ = study
    names = [variant["name"] for variant in result["variants"]]
    assert names == ["legacy_only", "legacy_interactions", "mae_qwk_objective", "opt_rounder"]
    root = config.data.artifacts_dir
    base = report.load_runs(root)["base_run"]
    for variant in result["variants"][:-1]:
        for track, entry in variant["tracks"].items():
            mae = base[track]["metrics"]["half_up"]["mae_raw"]
            assert entry["delta_mae"] == pytest.approx(entry["mae_raw"] - mae)
            assert entry["ci_95"][0] <= entry["delta_mae"] <= entry["ci_95"][1]
            assert entry["holm_p"] >= entry["wilcoxon_p"]
    assert result["variants"][-1]["tracks"]["A"]["metric"] == "mae_rounded"
    assert json.loads((root / "ablations/base_run.json").read_text("utf-8")) == result
    text = (root / "ablations/ABLATION_REPORT.md").read_text("utf-8")
    assert "Code check on 24 essays, not a result" in text and "Surface features only" in text


def test_saved_variants_are_kept_only_for_the_same_base(study) -> None:
    result, config, _ = study
    path = config.data.artifacts_dir / "ablations" / "base_run.json"
    identity = {key: result[key] for key in ("base", "row_id_hash", "base_metrics")}
    assert run_ablations._earlier_variants(path, identity) == result["variants"]
    assert run_ablations._earlier_variants(path, {**identity, "row_id_hash": "x"}) == []


def test_variants_change_one_component(repo_root) -> None:
    base = load_config(repo_root / "configs" / "v2_deberta_multitask.yaml")
    tabular = dict((v.name, c) for v, c in run_ablations.build_variants(base, "tabular"))
    assert "no_quantile_learners" not in tabular  # base.yaml has none
    assert all(c.ensemble.neural_runs == [base.name] for c in tabular.values())
    neural = dict((v.name, c) for v, c in run_ablations.build_variants(base, "neural"))
    assert set(neural) == {
        "coral_head", "corn_head", "no_awp", "no_monotonicity", "no_coupling",
        "attention_pooling", "uncertainty_weighting",
    }
    for name, config in neural.items():
        assert config.name == f"{base.name}__{name}" and config.ensemble.neural_runs == []
        before, after = base.model_dump(), config.model_dump()
        changed = [
            (section, key) for section in ("neural", "losses", "awp", "tabular", "features", "cv")
            for key in before[section] if before[section][key] != after[section][key]
        ]
        assert len(changed) == 1
    stack = load_config(repo_root / "configs" / "ensemble_stack.yaml")
    assert "no_quantile_learners" in {
        v.name for v, _ in run_ablations.build_variants(stack, "all")
    }
    assert run_ablations.build_variants(stack, "neural") == []


def test_holm() -> None:
    np.testing.assert_allclose(run_ablations.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    np.testing.assert_allclose(run_ablations.holm([0.5, 0.9]), [1.0, 1.0])


def _publish(study, root, name="baseline_v1", small=False) -> None:
    """Copy a real metrics.json under another name, marked as large enough to report."""
    _, config, _ = study
    for track in "ab":
        source = config.data.artifacts_dir / f"experiments/base_run/track_{track}/metrics.json"
        content = json.loads(source.read_text("utf-8")) | {"name": name, "small_sample": small}
        path = root / f"experiments/{name}/track_{track}/metrics.json"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(content), encoding="utf-8")


def test_results_table_never_shows_small_runs(study, tmp_path) -> None:
    empty = report.build_results_table(tmp_path)
    assert empty.count("baseline_v1") == 2 and report.TBD in empty and "Source" not in empty
    _publish(study, tmp_path, "tiny", small=True)
    assert report.build_results_table(tmp_path) == (
        empty + "\n\nCode check only, too few essays to report numbers: `tiny`."
    )


def test_results_table_and_documents(study, tmp_path) -> None:
    result, config, _ = study
    root, docs = tmp_path / "artifacts", tmp_path / "docs"
    _publish(study, root)
    (root / "ablations").mkdir()
    (root / "ablations/base_run.json").write_text(json.dumps(result), encoding="utf-8")
    table = report.build_results_table(root)
    metrics = report.load_runs(root)["baseline_v1"]["A"]["metrics"]["half_up"]
    line = next(x for x in table.splitlines() if x.startswith("| baseline_v1") and "A (in" in x)
    assert f"{metrics['mae_raw']:.4f}" in line and "tabular_only" in line
    assert "| Full stack | A (in-prompt) | TBD (awaiting GPU run)" in table
    assert f"24 essays, rows `{result['row_id_hash'][:12]}`" in table
    assert report.build_ablation_table(root).startswith(report.TBD)  # 24 rows: code check only

    docs.mkdir()
    block = "# T\n<!-- veriscore:{0}:start -->\nold\n<!-- veriscore:{0}:end -->\nkept\n"
    (docs / "a.md").write_text(block.format("results"), encoding="utf-8")
    (docs / "b.md").write_text(block.format("ablations"), encoding="utf-8")
    (docs / "c.md").write_text("no markers", encoding="utf-8")
    (docs / "CLAUDE_CODE_HANDOFF.md").write_text(block.format("results"), encoding="utf-8")
    assert [path.name for path in report.update_docs(root, docs)] == ["a.md", "b.md"]
    text = (docs / "a.md").read_text("utf-8")
    assert table in text and "old" not in text and text.endswith("kept\n")
    assert "old" in (docs / "CLAUDE_CODE_HANDOFF.md").read_text("utf-8")
    assert report.update_docs(root, docs) == []
    (docs / "c.md").write_text("<!-- veriscore:results:start -->", encoding="utf-8")
    with pytest.raises(ValueError, match="c.md.*unbalanced"):
        report.update_docs(root, docs)


def test_large_ablation_studies_are_reported(study, tmp_path) -> None:
    result = {**study[0], "small_sample": False}
    (tmp_path / "ablations").mkdir()
    (tmp_path / "ablations/base_run.json").write_text(json.dumps(result), encoding="utf-8")
    table = report.build_ablation_table(tmp_path)
    assert "Learned rounding thresholds" in table and "Holm" in table and report.TBD not in table


def test_figures(study, tmp_path, monkeypatch, capsys) -> None:
    _, config, _ = study
    root = config.data.artifacts_dir
    path = root / "experiments/base_run/track_a/metrics.json"
    original = path.read_text("utf-8")
    content = json.loads(original)
    probabilities = np.random.default_rng(0).uniform(size=(20, 16))
    bins = explain.calibration_table(probabilities, np.full(20, 6))
    content["neural"] = {"net": {"reliability": bins.to_dict("records")}}
    path.write_text(json.dumps(content), encoding="utf-8")
    try:
        written = export_plots.export(root, "base_run")
    finally:
        path.write_text(original, encoding="utf-8")
    assert len(written) == 2 * (3 * 2 + 1 + 1)
    assert all(p.stat().st_size > 1000 for p in written)
    assert {p.parent for p in written} == {root / "figures"}

    empty = tmp_path / "empty.yaml"
    empty.write_text(
        f"extends: {SMOKE.as_posix()}\ndata:\n  artifacts_dir: {(tmp_path / 'none').as_posix()}\n",
        encoding="utf-8",
    )
    assert export_plots.main(["--config", str(empty)]) == 1
    assert "run_pipeline.py --config" in capsys.readouterr().out
