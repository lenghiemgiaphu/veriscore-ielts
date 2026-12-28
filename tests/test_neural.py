"""Phase 3 tests: transformer scorer and fold training. Tiny random backbones, no downloads."""

import copy
import json

import numpy as np
import pandas as pd
import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import DebertaV2Config, ModernBertConfig, PreTrainedTokenizerFast

import veriscore.models.train_neural as training
from veriscore.config import NeuralConfig, load_config
from veriscore.data.splits import make_folds
from veriscore.models.awp import AWP
from veriscore.models.losses import MultiTaskOrdinalLoss, cumulative_probabilities
from veriscore.models.neural import (
    VeriScoreModel,
    _load_backbone,
    encode,
    format_input,
    llrd_param_groups,
    pad_batch,
)
from veriscore.models.train_neural import (
    CheckpointError,
    WeightsDiscardedError,
    inner_split,
    load_oof,
    optimizer_step,
    predict,
    run_cv,
    train_fold,
)
from veriscore.utils.hw import HardwareInfo, detect_hardware

SPECIAL = ["[PAD]", "[UNK]", "[CLS]", "[SEP]"]
WORDS = ["PROMPT", "IMAGE", "ESSAY", ":", ".", *(f"w{i}" for i in range(60))]
TINY = {
    "vocab_size": len(SPECIAL) + len(WORDS),
    "hidden_size": 16,
    "num_hidden_layers": 3,
    "num_attention_heads": 2,
    "intermediate_size": 24,
    "max_position_embeddings": 128,
    "pad_token_id": 0,
}


@pytest.fixture(scope="session")
def backbones(tmp_path_factory) -> dict[str, str]:
    """Local model folders with random weights and a word-level tokenizer."""
    vocabulary = {token: i for i, token in enumerate([*SPECIAL, *WORDS])}
    raw = Tokenizer(models.WordLevel(vocabulary, unk_token="[UNK]"))
    raw.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=raw, pad_token="[PAD]", unk_token="[UNK]", cls_token="[CLS]",
        sep_token="[SEP]",
    )
    deberta = DebertaV2Config(
        **TINY, relative_attention=True, position_buckets=8, norm_rel_ebd="layer_norm",
        share_att_key=True, pos_att_type=["p2c", "c2p"], type_vocab_size=0,
        position_biased_input=False,
    )
    modernbert = ModernBertConfig(**TINY, cls_token_id=2, sep_token_id=3)
    paths = {}
    torch.manual_seed(0)
    for name, config in {"deberta": deberta, "modernbert": modernbert}.items():
        path = tmp_path_factory.mktemp(name)
        _load_backbone("", config).save_pretrained(path)
        tokenizer.save_pretrained(path)
        paths[name] = str(path)
    return paths


@pytest.fixture(scope="session")
def tokenizer(backbones):
    return PreTrainedTokenizerFast.from_pretrained(backbones["deberta"])


def neural_config(backbone: str, **changes) -> NeuralConfig:
    settings = {
        "backbone": backbone, "max_length": 48, "last_n_layers": 2, "batch_size": 4,
        "grad_accum_steps": 2, "epochs": 2, "encoder_lr": 1e-3, "head_lr": 5e-2,
        "pooling": ["weighted_layer", "attention", "masked_mean"],
    }
    return NeuralConfig(**{**settings, **changes})


@pytest.fixture
def project(repo_root, tmp_path, backbones):
    config = load_config(repo_root / "configs" / "base.yaml")
    config.neural = neural_config(backbones["deberta"])
    config.data.artifacts_dir = tmp_path
    config.runtime.device = "cpu"
    config.runtime.precision = "fp32"
    return config


@pytest.fixture
def frame() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    rows = []
    for i in range(24):
        band = 5.0 + 0.5 * (i % 6)
        words = [f"w{int(band * 2)}", *(f"w{w}" for w in rng.integers(20, 60, 5 + i % 7))]
        rows.append(
            {
                "id": f"r{i:02d}", "prompt": f"w{30 + i % 8} w{40 + i % 8} w{50 + i % 8}.",
                "image_description": "w20 w21" if i % 2 else "", "essay": " ".join(words),
                "overall": band, "tr": band, "cc": band, "lr": band, "gra": band,
            }
        )
    return pd.DataFrame(rows)


def random_batch(size: int = 6, length: int = 10, seed: int = 0) -> dict[str, torch.Tensor]:
    ids = torch.randint(4, 60, (size, length), generator=torch.Generator().manual_seed(seed))
    return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}


# --- Input -------------------------------------------------------------------------------------


def test_format_input() -> None:
    assert format_input("P", "I", "E", "[SEP]") == "PROMPT: P [SEP] IMAGE: I [SEP] ESSAY: E"
    assert format_input("P", "  ", "E", "</s>") == "PROMPT: P </s> ESSAY: E"
    assert format_input("a [SEP] b", "", "E", "[SEP]").count("[SEP]") == 1


def test_encode_without_truncation_is_the_formatted_text(tokenizer) -> None:
    ids = encode(tokenizer, "w1 w2", "w3", "w4 w5", 64)
    text = format_input("w1 w2", "w3", "w4 w5", "[SEP]")
    assert tokenizer.decode(ids) == f"[CLS] {' '.join(tokenizer.tokenize(text))} [SEP]"


def test_essay_survives_truncation(tokenizer) -> None:
    essay = " ".join(f"w{i}" for i in range(20))
    long = " ".join(["w50"] * 200)
    ids = encode(tokenizer, "w40 w41", long, essay, 40)
    tokens = tokenizer.convert_ids_to_tokens(ids)
    assert len(ids) == 40
    assert tokens[-23:] == ["ESSAY", ":", *essay.split(), "[SEP]"]
    assert tokens[:5] == ["[CLS]", "PROMPT", ":", "w40", "w41"]  # the image goes first
    assert tokens[-24] == "[SEP]"

    # An essay that is too long by itself keeps its beginning and takes the whole input.
    only = tokenizer.convert_ids_to_tokens(encode(tokenizer, long, long, essay, 12))
    assert only == ["[CLS]", "ESSAY", ":", *essay.split()[:8], "[SEP]"]
    for limit in range(22, 30):
        assert len(encode(tokenizer, long, "", essay, limit)) <= limit


# --- Model -------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["deberta", "modernbert"])
@pytest.mark.parametrize("head", ["cumulative", "coral", "corn"])
def test_output_shape_and_gradients(backbones, name, head) -> None:
    model = VeriScoreModel(neural_config(backbones[name], head=head))
    model.enable_gradient_checkpointing()
    logits = model.train()(**random_batch())
    assert logits.shape == (6, 5, 16) and logits.dtype == torch.float32
    logits.square().sum().backward()
    unused = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
    assert unused == []


def test_modernbert_has_no_token_type_ids(backbones) -> None:
    batch = random_batch()
    segments = torch.ones_like(batch["input_ids"])
    seen = []
    model = VeriScoreModel(neural_config(backbones["modernbert"])).eval()
    model.backbone.register_forward_pre_hook(
        lambda module, args, kwargs: seen.append(set(kwargs)), with_kwargs=True
    )
    with torch.no_grad():
        plain, given = model(**batch), model(**batch, token_type_ids=segments)
    assert not any("token_type_ids" in kwargs for kwargs in seen)
    torch.testing.assert_close(plain, given)
    with pytest.raises(TypeError):  # what passing them would do
        model.backbone(**batch, token_type_ids=segments)


@pytest.mark.parametrize("name", ["deberta", "modernbert"])
def test_padding_does_not_change_the_output(backbones, name) -> None:
    model = VeriScoreModel(neural_config(backbones[name])).eval()
    short, long = [2, 10, 11, 12, 3], [2, *range(10, 30), 3]
    with torch.no_grad():
        alone = model(**pad_batch([short], 0))
        padded = model(**pad_batch([short, long], 0, multiple_of=8))
    torch.testing.assert_close(alone[0], padded[0], atol=1e-5, rtol=1e-4)


def test_coral_is_monotone(backbones) -> None:
    model = VeriScoreModel(neural_config(backbones["deberta"], head="coral"))
    with torch.no_grad():
        for parameter in model.head.parameters():
            parameter.normal_(std=5)
        logits = model.eval()(**random_batch(32))
    assert (logits.diff(dim=-1) <= 0).all()
    # A shared slope means that inputs differ by the same shift at every threshold.
    shift = logits[0] - logits[1]
    torch.testing.assert_close(shift, shift[:, :1].expand(-1, 16), atol=1e-4, rtol=1e-4)
    p = cumulative_probabilities(logits, "coral")
    assert (p.diff(dim=-1) <= 0).all()


@pytest.mark.parametrize("name", ["deberta", "modernbert"])
def test_llrd_groups_partition_the_parameters(backbones, name) -> None:
    model = VeriScoreModel(neural_config(backbones[name], head="coral"))
    groups = llrd_param_groups(model, 1e-2, 5e-1, 0.01, 0.5)
    grouped = [id(p) for g in groups for p in g["params"]]
    assert sorted(grouped) == sorted(id(p) for p in model.parameters())

    of = {id(p): g for g in groups for p in g["params"]}
    lr = {n: of[id(p)]["lr"] for n, p in model.named_parameters()}
    decay = {n: of[id(p)]["weight_decay"] for n, p in model.named_parameters()}
    for layer, expected in enumerate((2.5e-3, 5e-3, 1e-2)):  # the top layer keeps the full rate
        names = [n for n in lr if f"layer.{layer}." in n or f"layers.{layer}." in n]
        assert names and [lr[n] for n in names] == pytest.approx([expected] * len(names))
    embeddings = [rate for n, rate in lr.items() if "embeddings" in n]
    assert embeddings == pytest.approx([1.25e-3] * len(embeddings))
    assert {rate for n, rate in lr.items() if not n.startswith("backbone.")} == {5e-1}
    for n, p in model.named_parameters():
        assert (decay[n] == 0) == (p.ndim < 2 or "bias" in n), n


# --- Optimization ------------------------------------------------------------------------------


def step_once(model, sizes, *, awp=False, scaler_on=False):
    """Weights after one update on ten fixed rows, split into micro-batches of ``sizes``."""
    model = copy.deepcopy(model)
    batch, bands = random_batch(sum(sizes)), torch.linspace(4, 8.5, sum(sizes))
    bands = (bands * 2).round().div(2).unsqueeze(1).expand(-1, 5)
    starts = np.cumsum([0, *sizes])
    parts = [
        ({k: v[a:b] for k, v in batch.items()}, bands[a:b])
        for a, b in zip(starts, starts[1:], strict=False)
    ]
    amp = training._Amp(detect_hardware("cpu", "fp32"))
    scaler = torch.amp.GradScaler("cpu", init_scale=1024.0, enabled=scaler_on)
    loss, stepped = optimizer_step(
        model, MultiTaskOrdinalLoss(), parts, torch.optim.SGD(model.parameters(), lr=0.1), scaler,
        amp, max_grad_norm=0.5, awp=AWP(model, 0.1, 0.1) if awp else None,
    )
    assert stepped
    return loss, torch.cat([p.detach().flatten() for p in model.parameters()])


@pytest.fixture
def still_model(backbones):
    """Without dropout, so that two runs are comparable."""
    return VeriScoreModel(neural_config(backbones["deberta"], dropout=0.0)).eval()


def test_accumulation_equals_one_large_batch(still_model) -> None:
    loss, whole = step_once(still_model, [10])
    for sizes in ([5, 5], [4, 4, 2]):  # the second one has a short last micro-batch
        split_loss, split = step_once(still_model, sizes)
        assert split_loss == pytest.approx(loss, abs=1e-5)
        torch.testing.assert_close(split, whole, atol=1e-6, rtol=1e-4)


def test_awp_gradient_does_not_depend_on_the_loss_scale(still_model) -> None:
    _, clean = step_once(still_model, [5, 5])
    _, adversarial = step_once(still_model, [5, 5], awp=True)
    _, scaled = step_once(still_model, [5, 5], awp=True, scaler_on=True)
    assert (adversarial - clean).abs().max() > 1e-5
    torch.testing.assert_close(scaled, adversarial, atol=1e-6, rtol=1e-4)


@pytest.mark.parametrize("name", ["deberta", "modernbert"])
def test_mixed_precision_forward_and_step(backbones, name) -> None:
    amp = training._Amp(HardwareInfo("cpu", "cpu", 0.0, True, "bf16"))
    model = VeriScoreModel(neural_config(backbones[name], dropout=0.0)).eval()
    batch, bands = random_batch(), torch.full((6, 5), 6.5)
    with torch.no_grad():
        full = model(**batch)
        with amp.autocast():
            mixed = model(**batch)
    assert mixed.dtype == torch.float32
    torch.testing.assert_close(mixed, full, atol=0.05, rtol=0.05)
    _, stepped = optimizer_step(
        model, MultiTaskOrdinalLoss(), [(batch, bands)],
        torch.optim.AdamW(model.parameters(), lr=1e-3), amp.scaler(), amp, 1.0, AWP(model),
    )
    assert stepped and all(p.dtype == torch.float32 for p in model.parameters())


def test_non_finite_gradients_are_an_error(still_model) -> None:
    model = copy.deepcopy(still_model)
    model.head.linear.weight.data[0, 0] = float("nan")
    with pytest.raises(FloatingPointError):
        step_once(model, [4])


# --- Inner split -------------------------------------------------------------------------------


def test_inner_split_track_a_is_stratified_and_order_free() -> None:
    ids = np.array([f"r{i:03d}" for i in range(100)])
    bands = np.repeat([5.0, 6.0, 7.0, 8.0], 25)
    groups = np.arange(100) % 10
    fit, chosen = inner_split(ids, bands, groups, "A", 0.15, seed=1)
    assert len(chosen) == 15 and sorted([*fit, *chosen]) == list(range(100))
    assert np.unique(bands[chosen], return_counts=True)[1].min() >= 3

    shuffle = np.random.default_rng(0).permutation(100)
    _, again = inner_split(ids[shuffle], bands[shuffle], groups[shuffle], "A", 0.15, seed=1)
    assert set(ids[shuffle][again]) == set(ids[chosen])
    _, other = inner_split(ids, bands, groups, "A", 0.15, seed=2)
    assert set(other) != set(chosen)


def test_inner_split_track_b_keeps_clusters_whole() -> None:
    ids = [f"r{i:03d}" for i in range(100)]
    groups = np.repeat(np.arange(20), 5)
    fit, chosen = inner_split(ids, np.full(100, 6.0), groups, "B", 0.15, seed=1)
    assert len(chosen) == 15
    assert not set(groups[fit]) & set(groups[chosen])
    # One huge cluster cannot be selected; the smallest one is used instead.
    fit, chosen = inner_split(ids, np.full(100, 6.0), np.arange(100) // 60, "B", 0.15, seed=1)
    assert (len(fit), len(chosen)) == (60, 40)
    with pytest.raises(ValueError, match="two prompt clusters"):
        inner_split(ids, np.full(100, 6.0), np.zeros(100), "B", 0.15, seed=1)


# --- Cross-validation --------------------------------------------------------------------------


@pytest.mark.parametrize("track", ["A", "B"])
def test_oof_rows_are_never_seen_in_training(frame, project, monkeypatch, track) -> None:
    calls = []

    def spy(train, selection, config, fold, out_dir):
        calls.append((fold, set(train["id"]), set(selection["id"])))
        return train_fold(train, selection, config, fold, out_dir)

    monkeypatch.setattr(training, "train_fold", spy)
    project.neural.epochs = 1
    folds = make_folds(frame, track, n_splits=2)
    oof = run_cv(frame, folds, project, track)
    group_of = dict(zip(folds["id"], folds["group"], strict=True))
    assert len(calls) == 2
    for fold, fitted, selected in calls:
        scored = set(folds.loc[folds["fold"] == fold, "id"])
        assert fitted and selected
        assert not scored & (fitted | selected) and not fitted & selected
        assert scored | fitted | selected == set(frame["id"])
        if track == "B":
            assert not {group_of[i] for i in fitted} & {group_of[i] for i in selected}
        # The OOF values are those of this fold's checkpoint.
        rows = folds["fold"].to_numpy() == fold
        again = predict(oof.checkpoint_paths[fold], frame[rows], project)
        np.testing.assert_allclose(again.bands, oof.predictions[rows], atol=1e-5)
    assert np.isfinite(oof.predictions).all() and np.isfinite(oof.probabilities).all()


def test_val_fold_selection_is_opt_in(frame, project, monkeypatch) -> None:
    selections = []
    monkeypatch.setattr(
        training, "train_fold",
        lambda train, selection, *_: selections.append(set(selection["id"])) or 1 / 0,
    )
    project.neural.checkpoint_selection = "val_fold"
    folds = make_folds(frame, "A", n_splits=2)
    with pytest.raises(ZeroDivisionError):
        run_cv(frame, folds, project, "A")
    assert selections == [set(folds.loc[folds["fold"] == 0, "id"])]


def test_best_checkpoint_is_the_one_on_disk(frame, project, tmp_path) -> None:
    # A learning rate high enough for the error to go up and down between epochs.
    project.neural = project.neural.model_copy(
        update={"epochs": 6, "head_lr": 0.5, "early_stopping_patience": 6}
    )
    train, selection = frame[:16], frame[16:]
    path = train_fold(train, selection, project, 0, tmp_path)
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    errors = [epoch["selection_mae"] for epoch in manifest["history"]]
    assert manifest["best_selection_mae"] == min(errors) < max(errors)
    assert manifest["best_epoch"] == errors.index(min(errors))

    reloaded = predict(path, selection, project)
    mae = np.abs(reloaded.bands[:, 0] - selection["overall"].to_numpy()).mean()
    assert mae == pytest.approx(min(errors), abs=1e-5)
    # The row order of the request is kept even though batches are sorted by length.
    backwards = predict(path, selection[::-1], project)
    np.testing.assert_allclose(backwards.bands[::-1], reloaded.bands, atol=1e-5)
    recomputed = 1 + 0.5 * reloaded.probabilities.sum(axis=-1)
    np.testing.assert_allclose(recomputed, reloaded.bands, atol=1e-5)


def test_early_stopping(frame, project, tmp_path, monkeypatch) -> None:
    project.neural = project.neural.model_copy(update={"epochs": 6, "early_stopping_patience": 2})
    monkeypatch.setattr(
        training, "expected_band", lambda logits, head: torch.full((len(logits),), 6.0)
    )
    path = train_fold(frame[:16], frame[16:], project, 0, tmp_path)
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    assert (len(manifest["history"]), manifest["best_epoch"]) == (3, 0)


def test_selection_rows_must_not_be_training_rows(frame, project, tmp_path) -> None:
    with pytest.raises(ValueError, match="also training rows"):
        train_fold(frame[:10], frame[9:12], project, 0, tmp_path)


def test_resume_and_tampered_checkpoint(frame, project, monkeypatch) -> None:
    trained = []
    monkeypatch.setattr(
        training, "train_fold",
        lambda *args: trained.append(args[3]) or train_fold(*args),
    )
    project.neural.epochs = 1
    folds = make_folds(frame, "A", n_splits=2)
    first = run_cv(frame, folds, project, "A")
    second = run_cv(frame, folds, project, "A")
    assert trained == [0, 1]
    np.testing.assert_array_equal(first.predictions, second.predictions)

    weights = first.checkpoint_paths[1] / "model.safetensors"
    content = bytearray(weights.read_bytes())
    content[-1] ^= 1
    weights.write_bytes(content)
    with pytest.raises(CheckpointError, match="SHA-256"):
        predict(first.checkpoint_paths[1], frame[:2], project)
    third = run_cv(frame, folds, project, "A")
    assert trained == [0, 1, 1]
    np.testing.assert_allclose(third.predictions, first.predictions, atol=1e-6)

    (first.checkpoint_paths[0] / "manifest.json").unlink()  # interrupted before the end
    with pytest.raises(CheckpointError, match="did not finish"):
        predict(first.checkpoint_paths[0], frame[:2], project)
    project.losses.huber_weight = 0.3  # changes both folds
    run_cv(frame, folds, project, "A")
    assert trained == [0, 1, 1, 0, 1]
    run_cv(frame.assign(essay=frame["essay"] + " w59"), folds, project, "A")
    assert trained == [0, 1, 1, 0, 1, 0, 1]


def test_weights_can_be_discarded(frame, project, monkeypatch) -> None:
    trained = []
    monkeypatch.setattr(
        training, "train_fold",
        lambda *args: trained.append(args[3]) or train_fold(*args),
    )
    project.neural.epochs = 1
    folds = make_folds(frame, "A", n_splits=2)
    kept = run_cv(frame, folds, project, "A")
    assert trained == [0, 1]

    # Turning the option on reuses the finished folds and frees their space.
    project.neural.keep_checkpoints = False
    root = training.run_dir(project, "A")
    first = run_cv(frame, folds, project, "A")
    np.testing.assert_array_equal(first.predictions, kept.predictions)
    assert trained == [0, 1] and not list(root.rglob("*.safetensors"))
    with pytest.raises(WeightsDiscardedError):
        predict(root / "fold_0", frame[:2], project)

    # Resumes from the saved scores, also if it was stopped just before deleting the weights.
    (root / "oof.parquet").unlink()
    (root / "fold_1" / "model.safetensors").write_bytes(b"left over")
    again = run_cv(frame, folds, project, "A")
    assert trained == [0, 1] and not list(root.rglob("*.safetensors"))
    np.testing.assert_array_equal(again.predictions, first.predictions)
    np.testing.assert_array_equal(again.probabilities, first.probabilities)

    # Damaged scores, changed held-out text or settings are never reused.
    scores = root / "fold_0" / "predictions.parquet"
    scores.write_bytes(scores.read_bytes()[:-1] + b"x")
    run_cv(frame, folds, project, "A")
    assert trained == [0, 1, 0]
    project.losses.huber_weight = 0.3
    run_cv(frame, folds, project, "A")
    assert trained == [0, 1, 0, 0, 1]
    project.neural.keep_checkpoints = True  # the weights are wanted again
    run_cv(frame, folds, project, "A")
    assert trained == [0, 1, 0, 0, 1, 0, 1] and len(list(root.rglob("*.safetensors"))) == 2


def test_interrupted_before_scores_are_registered(frame, project, monkeypatch) -> None:
    """A crash while the scores are being saved must leave the weights in place."""
    project.neural.epochs, project.neural.keep_checkpoints = 1, False
    folds = make_folds(frame, "A", n_splits=2)

    def crash(*args):
        raise OSError("disk full")

    with monkeypatch.context() as patch:
        patch.setattr(training, "_save_oof", crash)
        with pytest.raises(OSError, match="disk full"):
            run_cv(frame, folds, project, "A")
    root = training.run_dir(project, "A")
    assert (root / "fold_0" / "model.safetensors").is_file()

    trained = []
    monkeypatch.setattr(
        training, "train_fold",
        lambda *args: trained.append(args[3]) or train_fold(*args),
    )
    run_cv(frame, folds, project, "A")
    assert trained == [1]


def test_oof_file_round_trip(frame, project) -> None:
    project.neural.epochs = 1
    folds = make_folds(frame, "A", n_splits=2)
    oof = run_cv(frame, folds, project, "A")
    path = training.run_dir(project, "A") / "oof.parquet"
    loaded = load_oof(path)
    assert loaded.ids == frame["id"].tolist()
    assert loaded.checkpoint_paths == oof.checkpoint_paths
    np.testing.assert_array_equal(loaded.probabilities, oof.probabilities)
    np.testing.assert_array_equal(load_oof(path, oof.ids[::-1]).predictions, oof.predictions[::-1])
    with pytest.raises(ValueError, match="other rows"):
        load_oof(path, oof.ids[:-1])

    with pytest.raises(ValueError, match="do not match"):
        run_cv(frame[::-1], folds, project, "A")


@pytest.mark.parametrize("reason", ["weight", "data"])
def test_untrained_sub_scores_are_nan(frame, project, reason) -> None:
    project.neural.epochs = 1
    if reason == "weight":  # baseline_v1
        project.losses.sub_score_weight = 0.0
        project.losses.coupling_weight = 0.0
    else:
        frame[["tr", "cc", "lr", "gra"]] = np.nan
    oof = run_cv(frame, make_folds(frame, "A", n_splits=2), project, "A")
    assert np.isfinite(oof.predictions[:, 0]).all()
    assert np.isnan(oof.predictions[:, 1:]).all() and np.isnan(oof.probabilities[:, 1:]).all()


def test_modernbert_with_corn_trains(frame, project, backbones, tmp_path) -> None:
    project.neural = neural_config(backbones["modernbert"], head="corn", epochs=1)
    project.losses.uncertainty_weighting = True
    path = train_fold(frame[:16], frame[16:], project, 0, tmp_path)
    result = predict(path, frame[16:], project)
    assert ((result.bands >= 1) & (result.bands <= 9)).all()
    assert (np.diff(result.probabilities, axis=-1) <= 1e-7).all()
