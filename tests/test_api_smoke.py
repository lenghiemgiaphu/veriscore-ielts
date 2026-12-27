"""Phase 5 tests: model selection, the HTTP contract and honest fallbacks."""

import io
import json
import shutil
from dataclasses import replace
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from veriscore import pipeline
from veriscore.api import service as service_module
from veriscore.api.app import MAX_CSV_BYTES, ScoringService, create_app
from veriscore.api.schemas import (
    AnalyzeResponse,
    HealthResponse,
    MetricsResponse,
    ModelTier,
    PredictRequest,
    PredictResponse,
)
from veriscore.config import load_config
from veriscore.data.ingest import Dataset
from veriscore.evaluation import explain
from veriscore.models.train_neural import (
    NeuralOOF,
    NeuralPrediction,
    _save_oof,
    checkpoint_hash,
    predict,
    train_fold,
)
from veriscore.utils.io import sha256_file

SMOKE_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "smoke_cpu.yaml"
PROMPT = "Some people think cities should fund public transport. Discuss both views."
ESSAY = (
    "Public transport is important for the people who live in a city. It is cheap, and it can "
    "reduce the number of cars on the road. However, some people think that it is not the best "
    "use of public money.\n\nIn my opinion, the government should pay for buses and trains."
)
DESCRIPTION = "Sales were 20% in 1990 and increased to 45% in 2000."
TASK1 = {
    "prompt": "The chart below shows sales. Summarise the information.",
    "essay": "In 1990 the sales were 20%.\r\nThey rose to 80% in 2000, which is a big change.",
    "image_description": DESCRIPTION,
}


@pytest.fixture(scope="module")
def trained(learnable_frame, tmp_path_factory):
    """Artifacts with a tabular run (tracks A and B) and an ensemble with fake neural scores."""
    root = tmp_path_factory.mktemp("artifacts")
    config = load_config(SMOKE_CONFIG)
    config.data.artifacts_dir = root
    config.cv.n_splits = 3
    config.tabular.n_estimators = 20
    data = Dataset(learnable_frame, "full_rubric")
    pipeline.run_pipeline(data, config)

    config.name, config.neural.enabled, config.ensemble.neural_runs = "full", True, ["fake"]
    config.cv.tracks = ["B"]
    folds = pipeline.load_parquet(root / "folds_track_b.parquet")
    y = learnable_frame["overall"].to_numpy()
    bands = np.repeat((y + np.random.default_rng(0).normal(0, 0.1, 60))[:, None], 5, axis=1)
    oof = NeuralOOF(
        folds["id"].tolist(), folds["fold"].to_numpy(), bands, np.full((60, 5, 16), 0.5), []
    )
    _save_oof(oof, root / "neural" / "fake" / "track_b" / "oof.parquet")
    pipeline.run_pipeline(data, config)
    return root


@pytest.fixture
def artifacts(trained, tmp_path):
    """A copy that a test may damage."""
    return shutil.copytree(trained, tmp_path / "artifacts")


def edit_reports(root, name="*", **changes):
    for path in root.glob(f"experiments/{name}/track_*/metrics.json"):
        report = json.loads(path.read_text(encoding="utf-8"))
        path.write_text(json.dumps(report | changes), encoding="utf-8")


def pin_checkpoints(root):
    """Rebuild the bundle of the "full" run as if it had been made with the checkpoints on disk."""
    folder = root / "experiments" / "full" / "track_b"
    bundle = pipeline.load_bundle(root, "full", "B")
    paths = [root / "neural" / "fake" / "track_b" / f"fold_{part.fold}" for part in bundle.folds]
    hashes = {"fake": [checkpoint_hash(path) for path in paths]}
    joblib.dump(replace(bundle, checkpoint_hashes=hashes), folder / "bundle.joblib")
    edit_reports(root, "full", bundle_sha256=sha256_file(folder / "bundle.joblib"))


@pytest.fixture
def fake_checkpoints(artifacts, monkeypatch):
    """Finished-looking checkpoints whose model returns 5 + fold / 10 for every target."""
    for fold in range(3):
        path = artifacts / "neural" / "fake" / "track_b" / f"fold_{fold}"
        path.mkdir()
        (path / "manifest.json").write_text(f'{{"sha256": "{fold}"}}', encoding="utf-8")
    pin_checkpoints(artifacts)

    class Fake:
        def __init__(self, path):
            self.fold = int(path.name[-1])

        def predict(self, frame):
            shape = (len(frame), 5)
            return NeuralPrediction(np.full(shape, 5 + self.fold / 10), np.zeros((*shape, 16)))

    monkeypatch.setattr(service_module, "Checkpoint", Fake)
    return artifacts


@pytest.fixture
def empty(tmp_path):
    return TestClient(create_app(tmp_path))


# --- Without a model ---------------------------------------------------------------------------


def test_health_reports_tier(empty) -> None:
    for path in ("/health", "/api/v1/health"):
        health = HealthResponse.model_validate(empty.get(path).json())
        assert health.status == "degraded"
        assert health.model_tier is ModelTier.HEURISTIC_FALLBACK
        assert health.fallback_reason == "no trained model was found"


def test_predict_contract(empty) -> None:
    response = empty.post("/api/v1/predict", json={"prompt": PROMPT, "essay": ESSAY})
    assert response.status_code == 200
    result = PredictResponse.model_validate(response.json())
    assert result.model_tier is ModelTier.HEURISTIC_FALLBACK and result.fallback_reason
    assert result.interval is None and result.rubric is None and result.model_name is None
    assert result.task_type == "task2" and result.latency_ms >= 0
    assert "never fitted" in result.warnings[0]
    assert any("at least 250" in warning for warning in result.warnings)


def test_heuristic_stays_on_the_scale() -> None:
    texts = ["!!!", "word", ESSAY, ESSAY * 200, "a" * 20_000, "one\n" * 5000]
    bands = [service_module.heuristic_band(text, "task2") for text in texts]
    assert all(1 <= band <= 9 for band in bands)


def test_batch_limit(empty) -> None:
    item = {"prompt": PROMPT, "essay": ESSAY}
    assert len(empty.post("/api/v1/batch", json={"items": [item] * 64}).json()["results"]) == 64
    refused = empty.post("/api/v1/batch", json={"items": [item] * 65})
    assert refused.status_code == 422
    assert ESSAY[:30] not in refused.text  # the input is not echoed
    assert empty.post("/api/v1/batch", json={"items": []}).status_code == 422


def test_metrics_empty_before_run(empty) -> None:
    for path in ("/metrics", "/api/v1/metrics"):
        assert empty.get(path).json() == {"available": False, "metrics": {}, "source_path": None}


@pytest.mark.parametrize(
    "body",
    [
        {"prompt": PROMPT},
        {"prompt": PROMPT, "essay": "   "},
        {"prompt": PROMPT, "essay": ESSAY, "extra": 1},
        {"prompt": PROMPT, "essay": "x" * 20_001},
        {"prompt": PROMPT, "essay": ESSAY, "task_type": "task3"},
    ],
)
def test_invalid_requests(empty, body) -> None:
    assert empty.post("/api/v1/predict", json=body).status_code == 422


def test_input_warnings(tmp_path) -> None:
    service = ScoringService(tmp_path)

    def warnings(**fields):
        return " ".join(service.predict(PredictRequest(**fields)).warnings)

    assert "too few to score" in warnings(prompt=PROMPT, essay="Too short.")
    assert "English" in warnings(prompt=PROMPT, essay="Die Katze sitzt auf dem Tisch. " * 20)
    assert "English" not in warnings(prompt=PROMPT, essay=ESSAY)
    assert "cannot be checked" in warnings(**TASK1 | {"image_description": ""})
    assert "no figures" in warnings(**TASK1 | {"image_description": "A map of a town."})
    assert "distinct figures" not in warnings(**TASK1)
    wrong = "In 1991 it was 21% and in 2002 it was 99%."
    assert "Only 0%" in warnings(**TASK1 | {"essay": wrong})


# --- Selection ---------------------------------------------------------------------------------


def test_small_runs_are_served_only_by_name(trained) -> None:
    automatic = ScoringService(trained)
    assert automatic.tier is ModelTier.HEURISTIC_FALLBACK
    assert automatic.metrics().available is False

    named = ScoringService(trained, "smoke_cpu")
    assert named.tier is ModelTier.TABULAR_ONLY
    assert named.run_name == "smoke_cpu" and named.bundle.track == "B"
    result = named.predict(PredictRequest(prompt=PROMPT, essay=ESSAY))
    assert result.model_name == "smoke_cpu"
    assert result.interval.nominal_coverage == pytest.approx(0.9)
    assert result.interval.lower <= result.overall_raw <= result.interval.upper
    assert service_module.SMALL_SAMPLE_WARNING in result.warnings
    assert any("four criteria" in warning for warning in result.warnings)

    unknown = ScoringService(trained, "../smoke_cpu")
    assert unknown.tier is ModelTier.HEURISTIC_FALLBACK
    assert "no finished experiment" in unknown.fallback_reason


def test_batch_equals_single_predictions(trained, learnable_frame) -> None:
    service = ScoringService(trained, "smoke_cpu")
    requests = [
        PredictRequest(prompt=row.prompt, essay=row.essay)
        for row in learnable_frame.iloc[[6, 0, 3]].itertuples()
    ]
    batch = service.predict_batch(requests)
    assert batch[0].overall_raw > batch[2].overall_raw > batch[1].overall_raw
    for request, result in zip(requests, batch, strict=True):
        assert service.predict(request).overall_raw == pytest.approx(result.overall_raw)
    assert service.predict_batch([]) == []


def test_damaged_bundles_fall_back(artifacts) -> None:
    folder = artifacts / "experiments" / "smoke_cpu"
    path = folder / "track_b" / "bundle.joblib"
    path.write_bytes(path.read_bytes() + b"x")
    service = ScoringService(artifacts, "smoke_cpu")
    assert service.bundle.track == "A"
    assert "integrity check" in service.fallback_reason

    (folder / "track_a" / "bundle.joblib").unlink()
    service = ScoringService(artifacts, "smoke_cpu")
    assert service.tier is ModelTier.HEURISTIC_FALLBACK and service.bundle is None
    assert str(artifacts) not in service.fallback_reason
    assert "experiments" not in service.fallback_reason


def test_missing_checkpoints_fall_back(artifacts) -> None:
    named = ScoringService(artifacts, "full")
    assert named.tier is ModelTier.HEURISTIC_FALLBACK
    assert "neural checkpoints" in named.fallback_reason

    edit_reports(artifacts, small_sample=False)
    automatic = ScoringService(artifacts)
    assert (automatic.run_name, automatic.tier) == ("smoke_cpu", ModelTier.TABULAR_ONLY)
    assert "full (track B): neural checkpoints" in automatic.fallback_reason


def test_automatic_choice(fake_checkpoints) -> None:
    root = fake_checkpoints / "experiments"
    edit_reports(fake_checkpoints, small_sample=False)
    assert ScoringService(fake_checkpoints).run_name == "full"
    shutil.copytree(root / "full", root / "v2_x")
    shutil.copytree(root / "full", root / "ensemble_stack__no_awp")
    assert ScoringService(fake_checkpoints).run_name == "v2_x"
    (root / "smoke_cpu" / "track_a" / "metrics.json").write_text("{broken", encoding="utf-8")
    assert ScoringService(fake_checkpoints, "smoke_cpu").bundle.track == "B"


def test_full_ensemble(fake_checkpoints, monkeypatch) -> None:
    seen = []

    def attributions(path, row, config, steps=16):
        seen.append(path)
        return [("Public", 0.4, 0, 6)]

    monkeypatch.setattr(explain, "token_attributions", attributions)
    service = ScoringService(fake_checkpoints, "full")
    assert service.tier is ModelTier.FULL_ENSEMBLE and service.fallback_reason is None
    assert service.health().status == "ok"
    result = service.predict(PredictRequest(prompt=PROMPT, essay=ESSAY))
    # The criteria are the mean of the three folds: 5.1, which rounds to 5.0.
    assert result.rubric.model_dump() == dict.fromkeys(("tr", "cc", "lr", "gra"), 5.0)

    analysis = service.analyze(PredictRequest(prompt=PROMPT, essay=ESSAY))
    assert analysis.attributions[0].token == "Public"
    assert seen[0].fold == 0
    assert analysis.features["deberta_pred"] == pytest.approx(5.1)


def test_real_checkpoints(artifacts, learnable_frame, tiny_encoder) -> None:
    """A tiny random encoder, saved and served without any fake."""
    config = load_config(SMOKE_CONFIG)
    config.neural = config.neural.model_copy(
        update={"backbone": str(tiny_encoder), "epochs": 1, "max_length": 48,
                "last_n_layers": 1, "gradient_checkpointing": False}
    )
    run = artifacts / "neural" / "fake" / "track_b"
    path = train_fold(learnable_frame[:12], learnable_frame[12:16], config, 0, run)
    assert path == run / "fold_0"
    for fold in (1, 2):
        shutil.copytree(path, run / f"fold_{fold}")

    assert ScoringService(artifacts, "full").tier is ModelTier.HEURISTIC_FALLBACK  # other weights
    pin_checkpoints(artifacts)
    service = ScoringService(artifacts, "full")
    assert service.tier is ModelTier.FULL_ENSEMBLE
    sample = learnable_frame[20:24]
    loaded = service._neural["fake"][0].predict(sample)
    # The service picks the device itself; fp16 on a GPU differs from fp32 on a CPU by about 0.001.
    config.runtime.device = config.runtime.precision = "auto"
    expected = predict(path, sample, config)
    np.testing.assert_allclose(loaded.bands, expected.bands, rtol=1e-5)
    np.testing.assert_allclose(loaded.probabilities, expected.probabilities, rtol=1e-5)

    analysis = service.analyze(PredictRequest(prompt=PROMPT, essay=ESSAY))
    assert analysis.prediction.rubric is not None and analysis.attributions
    for item in analysis.attributions:
        assert ESSAY[item.start : item.end] == item.token

    weights = run / "fold_1" / "model.safetensors"
    weights.write_bytes(weights.read_bytes()[:-1] + b"\x7f")
    assert ScoringService(artifacts, "full").tier is ModelTier.HEURISTIC_FALLBACK


# --- Trained model over HTTP -------------------------------------------------------------------


def test_metrics_after_a_run(artifacts) -> None:
    edit_reports(artifacts, name="smoke_cpu", small_sample=False)
    client = TestClient(create_app(artifacts))
    result = MetricsResponse.model_validate(client.get("/metrics").json())
    assert result.available and set(result.metrics) == {"smoke_cpu/track_a", "smoke_cpu/track_b"}
    saved = json.loads(
        (artifacts / "experiments/smoke_cpu/track_b/metrics.json").read_text(encoding="utf-8")
    )
    values = result.metrics["smoke_cpu/track_b"]
    assert values["mae_raw"] == saved["metrics"]["half_up"]["mae_raw"]
    assert values["coverage"] == saved["intervals"]["coverage"]
    assert str(artifacts) not in result.source_path


def test_environment_settings(trained, monkeypatch) -> None:
    monkeypatch.setenv("VERISCORE_ARTIFACTS", str(trained))
    monkeypatch.setenv("VERISCORE_RUN", "smoke_cpu")
    assert create_app().state.service.run_name == "smoke_cpu"


def test_analyze_task1_with_a_wrong_number(trained) -> None:
    client = TestClient(create_app(trained, "smoke_cpu"))
    response = client.post("/api/v1/analyze", json=TASK1)
    assert response.status_code == 200
    result = AnalyzeResponse.model_validate(response.json())
    checks = {check.text: check for check in result.factual.numbers}
    assert checks["20%"].supported and not checks["80%"].supported
    assert result.factual.missing == ["45%"]
    for check in result.factual.numbers:  # spans survive the Windows line break
        assert TASK1["essay"][check.start : check.end] == check.text
    assert result.prediction.task_type == "task1"
    sizes = [abs(item.contribution) for item in result.contributions]
    assert 0 < len(sizes) <= 15 and sizes == sorted(sizes, reverse=True)
    assert result.attributions == [] and result.tips
    assert all(np.isfinite(list(result.features.values())))


def test_spans_index_the_essay_as_sent(empty) -> None:
    essay = "\n  " + TASK1["essay"] + "  \n"
    response = empty.post("/api/v1/analyze", json=TASK1 | {"essay": essay})
    numbers = AnalyzeResponse.model_validate(response.json()).factual.numbers
    assert len(numbers) == 4
    assert all(essay[item.start : item.end] == item.text for item in numbers)
    assert empty.post("/api/v1/predict", json={"prompt": "p", "essay": " \n "}).status_code == 422


def test_analyze_without_a_model(empty) -> None:
    response = empty.post("/api/v1/analyze", json={"prompt": PROMPT, "essay": ESSAY})
    result = AnalyzeResponse.model_validate(response.json())
    assert result.factual is None and result.contributions == [] and result.features


def post_csv(client, body, content_type="text/csv"):
    return client.post("/api/v1/batch/csv", content=body, headers={"content-type": content_type})


def test_csv_batch(trained) -> None:
    client = TestClient(create_app(trained, "smoke_cpu"))
    table = pd.DataFrame(
        {
            "Essay ID": ["=HYPERLINK(1)", "b", "＋1"],
            "Question": [PROMPT, TASK1["prompt"], PROMPT],
            "Text": [ESSAY, TASK1["essay"], ESSAY],
            "score": ["not a band", "", "9"],  # labels are ignored
        }
    )
    response = post_csv(client, table.to_csv(index=False), "text/csv; charset=utf-8")
    assert response.status_code == 200, response.text
    assert response.headers["content-type"].startswith("text/csv")
    scored = pd.read_csv(io.BytesIO(response.content))
    assert scored["id"].tolist() == ["'=HYPERLINK(1)", "b", "'＋1"]
    assert scored["task_type"].tolist() == ["task2", "task1", "task2"]
    assert set(scored["model_tier"]) == {"tabular_only"} and scored["fallback_reason"].notna().all()
    assert scored["overall"].between(1, 9).all() and scored["tr"].isna().all()
    assert (scored["lower"] <= scored["upper"]).all()


@pytest.mark.parametrize(
    ("body", "status", "message"),
    [
        (b"", 422, "readable CSV"),
        (b"prompt\nonly prompts\n", 422, "missing required"),
        (b"prompt,essay\n\xff\xfe,x\n", 422, "UTF-8"),
        (b"prompt,essay\na,\n", 422, "row 1, essay"),
        (b"prompt,essay\na,b,c\n", 422, "more fields"),
        (b"prompt,essay\na," + b"x" * 20_001, 422, "row 1, essay"),
        (b"prompt,essay\n" + b"a,b\n" * 501, 413, "500 rows"),
        (b"x" * (MAX_CSV_BYTES + 1), 413, "5 MB"),
    ],
)
def test_csv_rejects(empty, body, status, message) -> None:
    response = post_csv(empty, body)
    assert response.status_code == status
    assert message in str(response.json()["detail"])


def test_csv_needs_the_right_type(empty) -> None:
    assert post_csv(empty, b"{}", "application/json").status_code == 415
