"""Phase 4 tests: the full run, its artifacts, the comparison and the serving bundle."""

import json

import numpy as np
import pandas as pd
import pytest

from scripts.run_pipeline import main
from veriscore import pipeline
from veriscore.api.schemas import ModelTier, PredictRequest
from veriscore.api.service import ScoringService
from veriscore.config import load_config
from veriscore.data.ingest import Dataset
from veriscore.models.train_neural import NeuralOOF, _save_oof
from veriscore.utils.io import load_parquet


@pytest.fixture
def config(repo_root, tmp_path):
    config = load_config(repo_root / "configs" / "smoke_cpu.yaml")
    config.data.artifacts_dir = tmp_path
    config.cv.n_splits = 3
    config.tabular.n_estimators = 20
    return config


def test_combine_picks_median_rubric_and_scale() -> None:
    quantile = np.array([[4.0, 6.0, 7.0], [5.0, 5.0, 5.0]])
    neural = {"n": np.array([[6.0, 5, 5, 6, 6], [5.0, 7, 7, 7, 7]])}
    result = pipeline.combine({"q": quantile, "m": np.array([6.0, 5.0])}, neural, [0.05, 0.5, 0.95])
    assert result.names == ["q", "m", "neural:n", "neural:n:rubric"]
    np.testing.assert_allclose(result.matrix, [[6, 6, 6, 5.5], [5, 5, 5, 7]])
    np.testing.assert_allclose(result.scales, 0.25 + result.matrix.std(axis=1) + [3, 0])
    neural["n"][:, 1:] = np.nan
    assert "neural:n:rubric" not in pipeline.combine({"q": quantile}, neural, [0.05, 0.5]).names


def test_run_writes_consistent_artifacts(learnable_frame, config) -> None:
    summary = pipeline.run_pipeline(Dataset(learnable_frame, "full_rubric"), config)
    root = config.data.artifacts_dir / "experiments" / "smoke_cpu"
    assert json.loads((root / "summary.json").read_text(encoding="utf-8")) == summary
    assert summary["model_tier"] == "tabular_only" and summary["fallback_reason"]
    assert summary["small_sample"] is True
    for track in "ab":
        report = json.loads((root / f"track_{track}" / "metrics.json").read_text("utf-8"))
        rows = load_parquet(root / f"track_{track}" / "predictions.parquet")
        assert rows["id"].tolist() == learnable_frame["id"].tolist()
        assert set(rows["model_tier"]) == {"tabular_only"}
        errors = (rows["raw"] - rows["overall"]).abs()
        assert report["metrics"]["half_up"]["mae_raw"] == pytest.approx(errors.mean())
        inside = rows["overall"].between(rows["lower"], rows["upper"])
        assert report["intervals"]["coverage"] == pytest.approx(inside.mean())
        np.testing.assert_allclose(np.sum(list(report["blend_weights"].values()), axis=0), 1)
        importance = load_parquet(root / f"track_{track}" / "importance.parquet")
        assert importance["mean_abs_contribution"].is_monotonic_decreasing
        assert importance["mean_abs_contribution"].iloc[0] > 0
        assert report["importance_explained_weight"] == pytest.approx(1)
        # Rows on which the models happen to agree must not blow up every interval.
        assert report["intervals"]["mean_width"] < 2.5
    # The signal is strong, so the stack has to beat predicting the training mean.
    report = json.loads((root / "track_a" / "metrics.json").read_text("utf-8"))
    assert (
        report["metrics"]["half_up"]["mae_raw"] < 0.7 * report["floors"]["fold_mean"]["mae_raw"]
    )


def test_bundle_scores_new_essays(learnable_frame, config) -> None:
    pipeline.run_track(Dataset(learnable_frame, "full_rubric"), config, "A")
    bundle = pipeline.load_bundle(config.data.artifacts_dir, "smoke_cpu", "A")
    assert bundle.tier is ModelTier.TABULAR_ONLY
    new = learnable_frame[["prompt", "essay", "image_description"]].iloc[[6, 0]]
    scored = bundle.score(new)
    assert scored.raw[0] > scored.raw[1]
    assert scored.rubric is None
    assert ((scored.lower <= scored.raw) & (scored.raw <= scored.upper)).all()
    np.testing.assert_allclose(bundle.score(new[1:]).raw, scored.raw[1:])

    path = config.data.artifacts_dir / "experiments" / "smoke_cpu" / "track_a" / "bundle.joblib"
    path.write_bytes(path.read_bytes() + b"x")
    with pytest.raises(pipeline.BundleError, match="SHA-256"):
        pipeline.load_bundle(config.data.artifacts_dir, "smoke_cpu", "A")
    with pytest.raises(pipeline.BundleError, match="no finished run"):
        pipeline.load_bundle(config.data.artifacts_dir, "other", "A")


def test_neural_runs_join_the_stack(learnable_frame, config, tmp_path) -> None:
    """Saved neural out-of-fold scores are loaded, blended and used by the bundle."""
    config.neural.enabled = True
    config.ensemble.neural_runs = ["fake"]
    data = Dataset(learnable_frame, "full_rubric")
    with pytest.raises(FileNotFoundError, match="configs/fake.yaml"):
        pipeline.run_track(data, config, "A")

    folds = load_parquet(tmp_path / "folds_track_a.parquet")
    y = learnable_frame["overall"].to_numpy()
    bands = np.repeat((y + np.random.default_rng(0).normal(0, 0.1, 60))[:, None], 5, axis=1)
    steps = 1 + 0.5 * np.arange(16)
    probabilities = np.repeat((y[:, None] > steps).astype(float)[:, None], 5, axis=1)
    path = tmp_path / "neural" / "fake" / "track_a" / "oof.parquet"
    oof = NeuralOOF(folds["id"].tolist(), folds["fold"].to_numpy(), bands, probabilities, [])
    _save_oof(oof, path)

    report = pipeline.run_track(data, config, "A")
    assert report["model_tier"] == "full_ensemble" and report["fallback_reason"] is None
    assert report["neural"]["fake"]["ece"] == pytest.approx(0)
    reliability = pd.DataFrame(report["neural"]["fake"]["reliability"])
    assert reliability["n"].sum() == 60 * 16
    np.testing.assert_allclose(reliability["observed"], reliability["mean_predicted"])
    assert set(report["neural"]["fake"]["sub_scores"]) == {"tr", "cc", "lr", "gra"}
    assert report["metrics"]["half_up"]["mae_raw"] < 0.15

    bundle = pipeline.load_bundle(tmp_path, "smoke_cpu", "A")
    scored = bundle.score(learnable_frame, {"fake": [bands] * 3})
    assert scored.rubric.shape == (60, 4)
    assert np.abs(scored.raw - y).mean() < 0.15
    with pytest.raises(ValueError, match="neural runs"):
        bundle.score(learnable_frame)


def test_train_stack_and_serve(learnable_frame, config, tmp_path, tiny_encoder) -> None:
    """The GPU procedure in small: train a transformer, stack it, reuse it, serve both runs."""
    neural = config.neural
    neural.enabled, neural.backbone, neural.epochs = True, str(tiny_encoder), 1
    neural.max_length, neural.last_n_layers, neural.batch_size = 48, 2, 8
    neural.keep_checkpoints = True
    config.awp.enabled, config.awp.start_epoch = True, 0
    config.cv.tracks, config.name = ["B"], "v2_tiny"
    data = Dataset(learnable_frame, "full_rubric")
    summary = pipeline.run_pipeline(data, config)
    assert summary["model_tier"] == "full_ensemble"

    config.name, config.ensemble.neural_runs = "ensemble_tiny", ["v2_tiny"]
    config.evaluation.reference_model = "v2_tiny"
    summary = pipeline.run_pipeline(data, config)
    assert summary["tracks"]["B"]["comparison"]["available"] is True

    request = PredictRequest(prompt="Discuss.", essay=learnable_frame["essay"][6])
    for run in ("v2_tiny", "ensemble_tiny"):
        service = ScoringService(tmp_path, run)
        assert service.tier is ModelTier.FULL_ENSEMBLE, service.fallback_reason
        analysis = service.analyze(request)
        assert analysis.prediction.rubric is not None and analysis.attributions

    # Without weights the results are the same, but the service has to say why it cannot score.
    before = load_parquet(tmp_path / "experiments/ensemble_tiny/track_b/predictions.parquet")
    config.name, config.ensemble.neural_runs, neural.keep_checkpoints = "v2_tiny", [], False
    pipeline.run_pipeline(data, config)
    config.name, config.ensemble.neural_runs = "ensemble_tiny", ["v2_tiny"]
    pipeline.run_pipeline(data, config)
    assert not list(tmp_path.glob("neural/**/*.safetensors"))
    after = load_parquet(tmp_path / "experiments/ensemble_tiny/track_b/predictions.parquet")
    np.testing.assert_array_equal(after["raw"], before["raw"])
    service = ScoringService(tmp_path, "ensemble_tiny")
    assert service.tier is ModelTier.HEURISTIC_FALLBACK
    assert "were not kept" in service.fallback_reason


def test_training_without_a_gpu_fails_early(learnable_frame, config, monkeypatch) -> None:
    from veriscore.utils.hw import HardwareInfo

    monkeypatch.setattr(
        pipeline, "detect_hardware", lambda *a: HardwareInfo("cpu", "cpu", 0, False, "fp32")
    )
    config.neural.enabled = True
    config.runtime.device = "auto"
    with pytest.raises(RuntimeError, match="no GPU"):
        pipeline.run_track(Dataset(learnable_frame, "full_rubric"), config, "A")


def test_comparison_with_the_reference(learnable_frame, config) -> None:
    data = Dataset(learnable_frame, "full_rubric")
    first = pipeline.run_track(data, config, "B")
    assert first["comparison"] == {
        "reference": "baseline_v1", "available": False, "reason": "no saved reference run",
    }
    config.name = "baseline_v1"
    assert pipeline.run_track(data, config, "B")["comparison"]["available"] is False
    config.name = "smoke_cpu"
    same = pipeline.run_track(data, config, "B")["comparison"]
    assert same["available"] is True
    assert same["mae_raw"] == {"difference": 0.0, "ci_95": [0.0, 0.0], "wilcoxon_p": 1.0}

    path = config.data.artifacts_dir / "experiments" / "baseline_v1" / "track_b"
    other = load_parquet(path / "predictions.parquet")
    other["fold"] = (other["fold"] + 1) % 3
    other.to_parquet(path / "predictions.parquet")
    changed = pipeline.run_track(data, config, "B")["comparison"]
    assert changed["reason"] == "the folds differ"


def test_smoke_command_on_the_sample(sample_csv, repo_root, tmp_path, capsys) -> None:
    config = tmp_path / "smoke.yaml"
    config.write_text(
        f"extends: {(repo_root / 'configs' / 'smoke_cpu.yaml').as_posix()}\n"
        f"data:\n  csv_path: missing.csv\n  artifacts_dir: {(tmp_path / 'out').as_posix()}\n",
        encoding="utf-8",
    )
    assert main(["--config", str(config), "--data", str(sample_csv)]) == 0
    output = capsys.readouterr().out
    assert "tabular_only" in output and "Too few essays" in output
    rows = pd.read_parquet(tmp_path / "out/experiments/smoke_cpu/track_b/predictions.parquet")
    assert len(rows) == 5
    assert rows[["raw", "rounded", "lower", "upper"]].stack().between(1, 9).all()
