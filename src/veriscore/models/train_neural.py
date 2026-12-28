"""Fold training and out-of-fold inference.

Selecting the best epoch on the fold that is later scored makes that fold's OOF optimistic. With
``checkpoint_selection: inner_val`` (the default) the epoch is chosen on rows held out of the
training fold, and the scored fold is not even passed to :func:`train_fold`.

Layout under ``artifacts/neural/<config name>/track_<a|b>/``::

    oof.parquet                    out-of-fold bands and threshold probabilities
    fold_<k>/model.safetensors     best epoch
    fold_<k>/backbone/, tokenizer/ architecture and tokenizer, enough to load without a download
    fold_<k>/manifest.json         SHA-256, config snapshot, row hashes and training history
    fold_<k>/predictions.parquet   held-out scores, only with ``keep_checkpoints: false``

The manifest is written last, so a fold without one is unfinished and is trained again.

With ``keep_checkpoints: false`` the weights of a fold are deleted after its held-out scores are
saved and recorded in the manifest, in that order. An interrupted run therefore never loses a
finished fold, and at most one fold's weights are on disk.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import Tensor, nn

from veriscore.config import NeuralConfig, ProjectConfig
from veriscore.data.ingest import detect_mode
from veriscore.data.splits import Track
from veriscore.models.awp import AWP
from veriscore.models.losses import (
    NUM_THRESHOLDS,
    TARGETS,
    MultiTaskOrdinalLoss,
    cumulative_probabilities,
    expected_band,
)
from veriscore.models.neural import VeriScoreModel, encode, llrd_param_groups, pad_batch
from veriscore.utils.hw import HardwareInfo, detect_hardware
from veriscore.utils.io import load_parquet, row_id_hash, save_json, save_parquet, sha256_file
from veriscore.utils.seed import seed_everything

logger = logging.getLogger(__name__)

_WEIGHTS, _MANIFEST = "model.safetensors", "manifest.json"
_FOLD_SCORES = "predictions.parquet"
_DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16}


class CheckpointError(RuntimeError):
    """A checkpoint is incomplete or its weights do not match the manifest."""


class WeightsDiscardedError(CheckpointError):
    """The fold is finished, but ran with ``keep_checkpoints: false``."""


@dataclass(frozen=True)
class NeuralPrediction:
    bands: np.ndarray  # (N, 5), TARGETS order; NaN for targets the model was not trained on
    probabilities: np.ndarray  # (N, 5, 16), P(y > threshold)


@dataclass(frozen=True)
class NeuralOOF:
    ids: list[str]
    folds: np.ndarray  # (N,)
    predictions: np.ndarray  # (N, 5), bands in TARGETS order
    probabilities: np.ndarray  # (N, 5, 16)
    checkpoint_paths: list[Path]  # index = fold


@dataclass(frozen=True)
class _Amp:
    hardware: HardwareInfo

    def autocast(self) -> torch.amp.autocast:
        precision = self.hardware.precision
        return torch.amp.autocast(
            self.hardware.device, dtype=_DTYPES.get(precision), enabled=precision != "fp32"
        )

    def scaler(self) -> torch.amp.GradScaler:
        return torch.amp.GradScaler(
            self.hardware.device, enabled=self.hardware.precision == "fp16"
        )


def inner_split(
    ids: Sequence[str],
    bands: np.ndarray,
    groups: np.ndarray,
    track: Track,
    fraction: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Positions (fit, selection) inside one training fold. Independent of row order.

    Track A sorts rows by band and samples at regular steps, which keeps the band distribution
    even when some bands have a single row. Track B moves whole prompt clusters, so the epoch is
    chosen on unseen prompts, as in the outer split.
    """
    n = len(ids)
    if n < 2:
        raise ValueError("an inner split needs at least two training rows")
    target = min(max(1, round(fraction * n)), n - 1)
    rng = np.random.default_rng(seed)
    order = np.argsort(np.asarray(ids, dtype=str), kind="stable")
    chosen = np.zeros(n, dtype=bool)
    if track == "A":
        order = rng.permutation(order)
        order = order[np.argsort(np.asarray(bands)[order], kind="stable")]
        steps = (np.arange(target) + rng.random()) * n / target
        chosen[order[steps.astype(int)]] = True
    else:
        # Clusters in order of their first ID, because label numbers depend on the whole dataset.
        clusters = rng.permutation(pd.unique(np.asarray(groups)[order]))
        if len(clusters) < 2:
            raise ValueError("Track B needs at least two prompt clusters in every training fold")
        sizes = {cluster: int((groups == cluster).sum()) for cluster in clusters}
        for cluster in clusters:
            if chosen.sum() + sizes[cluster] <= target:
                chosen |= groups == cluster
        if not chosen.any():
            chosen = groups == min(clusters, key=sizes.get)
    return np.flatnonzero(~chosen), np.flatnonzero(chosen)


def _encode_frame(tokenizer: Any, frame: pd.DataFrame, max_length: int) -> list[list[int]]:
    return [
        encode(tokenizer, prompt, image, essay, max_length)
        for prompt, image, essay in zip(
            frame["prompt"], frame["image_description"], frame["essay"], strict=True
        )
    ]


def _infer(
    model: VeriScoreModel, sequences: list[list[int]], pad: int, batch_size: int, amp: _Amp
) -> Tensor:
    """Logits (N, 5, 16) on the CPU, in input order. Batches are sorted by length."""
    device = amp.hardware.device
    order = sorted(range(len(sequences)), key=lambda i: len(sequences[i]))
    logits = torch.empty(len(sequences), len(TARGETS), NUM_THRESHOLDS)
    was_training = model.training
    model.eval()
    with torch.no_grad(), amp.autocast():
        for start in range(0, len(order), batch_size):
            rows = order[start : start + batch_size]
            batch = pad_batch([sequences[i] for i in rows], pad, 8 if device == "cuda" else 1)
            logits[rows] = model(**{k: v.to(device) for k, v in batch.items()}).float().cpu()
    model.train(was_training)
    return logits


def optimizer_step(
    model: nn.Module,
    criterion: MultiTaskOrdinalLoss,
    micro_batches: Sequence[tuple[dict[str, Tensor], Tensor]],
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    amp: _Amp,
    max_grad_norm: float,
    awp: AWP | None = None,
) -> tuple[float, bool]:
    """One update from accumulated micro-batches. Returns (clean loss, whether weights changed).

    Micro-batches are weighted by their row count, so a short last group is a smaller batch and
    not a weaker gradient.
    """
    total_rows = sum(len(bands) for _, bands in micro_batches)
    parameters = [p for group in optimizer.param_groups for p in group["params"]]

    def accumulate() -> float:
        summed = 0.0
        for batch, bands in micro_batches:
            with amp.autocast():
                loss = criterion(model(**batch), bands)["total"] * (len(bands) / total_rows)
            scaler.scale(loss).backward()
            summed += loss.item()
        return summed

    optimizer.zero_grad(set_to_none=True)
    clean_loss = accumulate()
    scaler.unscale_(optimizer)
    finite = all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in parameters)
    if awp is not None and finite:
        # unscale_ may run only once per step. The adversarial gradients arrive scaled, so the
        # clean ones are scaled again, and the sum is divided by the same factor. This needs no
        # second copy of the gradients.
        scale = scaler.get_scale()
        awp.attack()
        try:
            _multiply_gradients(parameters, scale)
            accumulate()
            _multiply_gradients(parameters, 1 / scale)
        finally:
            awp.restore()
    norm = torch.nn.utils.clip_grad_norm_(parameters, max_grad_norm)
    if finite and not torch.isfinite(norm):
        # Overflow in the adversarial pass, which the scaler has not seen.
        if not scaler.is_enabled():
            raise FloatingPointError("the adversarial gradients are not finite")
        scaler.update(scaler.get_scale() * 0.5)
        return clean_loss, False
    if not finite and not scaler.is_enabled():
        raise FloatingPointError("the gradients are not finite; lower the learning rate")
    scaler.step(optimizer)
    scaler.update()
    return clean_loss, finite


def _multiply_gradients(parameters: Sequence[nn.Parameter], factor: float) -> None:
    if factor != 1.0:
        for parameter in parameters:
            if parameter.grad is not None:
                parameter.grad.mul_(factor)


def _cosine_with_warmup(step: int, warmup: int, total: int) -> float:
    if step < warmup:
        return (step + 1) / (warmup + 1)
    return 0.5 * (1 + math.cos(math.pi * min(1.0, (step - warmup) / max(1, total - warmup))))


def _training_settings(config: ProjectConfig) -> dict[str, Any]:
    """The part of the config that determines the weights of a fold."""
    return _select_settings(config.model_dump(mode="json"))


def _select_settings(snapshot: dict[str, Any]) -> dict[str, Any]:
    settings = {key: snapshot.get(key) for key in ("name", "seed", "neural", "losses", "awp")}
    # Keeping the weights does not change them.
    settings["neural"] = {
        key: value for key, value in snapshot["neural"].items() if key != "keep_checkpoints"
    }
    return settings


def _rows_hash(frame: pd.DataFrame) -> str:
    """Hash of IDs, texts and labels, independent of row order."""
    columns = ["id", "prompt", "image_description", "essay", *TARGETS]
    rows = sorted(json.dumps(row) for row in frame[columns].astype(str).to_numpy().tolist())
    return hashlib.sha256("\n".join(rows).encode("utf-8")).hexdigest()


def _save_weights(model: nn.Module, path: Path) -> None:
    from safetensors.torch import save_file

    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    save_file(state, str(temp))
    temp.replace(path)


def train_fold(
    train: pd.DataFrame, selection: pd.DataFrame, config: ProjectConfig, fold: int, out_dir: Path
) -> Path:
    """Fit on ``train`` and keep the epoch with the lowest overall-band MAE on ``selection``.

    Returns the checkpoint directory ``out_dir/fold_<fold>``.
    """
    from transformers import AutoTokenizer

    overlap = set(train["id"]) & set(selection["id"])
    if overlap:
        raise ValueError(f"{len(overlap)} selection row(s) are also training rows")
    neural = config.neural
    seed_everything(config.seed + fold)
    amp = _Amp(detect_hardware(config.runtime.device, config.runtime.precision))
    device = amp.hardware.device
    path = Path(out_dir) / f"fold_{fold}"
    (path / _MANIFEST).unlink(missing_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(neural.backbone)
    model = VeriScoreModel(neural).to(device)
    if neural.gradient_checkpointing:
        model.enable_gradient_checkpointing()
    criterion = MultiTaskOrdinalLoss(
        monotonicity_weight=config.losses.monotonicity_weight,
        coupling_weight=config.losses.coupling_weight,
        uncertainty_weighting=config.losses.uncertainty_weighting,
        head=neural.head,
        sub_score_weight=config.losses.sub_score_weight,
        huber_weight=config.losses.huber_weight,
    ).to(device)
    groups = llrd_param_groups(
        model, neural.encoder_lr, neural.head_lr, neural.weight_decay, neural.llrd
    )
    learned = [p for p in criterion.parameters() if p.requires_grad]
    if learned:
        groups.append({"params": learned, "lr": neural.head_lr, "weight_decay": 0.0})
    optimizer = torch.optim.AdamW(groups)

    sequences = _encode_frame(tokenizer, train, neural.max_length)
    selection_sequences = _encode_frame(tokenizer, selection, neural.max_length)
    bands = torch.tensor(train[list(TARGETS)].to_numpy(dtype=float), dtype=torch.float32)
    truth = selection["overall"].to_numpy(dtype=float)
    group_rows = neural.batch_size * neural.grad_accum_steps
    steps_per_epoch = math.ceil(len(train) / group_rows)
    total_steps = steps_per_epoch * neural.epochs
    warmup = int(neural.warmup_ratio * total_steps)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: _cosine_with_warmup(step, warmup, total_steps)
    )
    scaler = amp.scaler()
    awp = AWP(model, config.awp.adv_lr, config.awp.adv_eps) if config.awp.enabled else None
    generator = torch.Generator().manual_seed(config.seed + fold)

    best, best_epoch, history = math.inf, -1, []
    for epoch in range(neural.epochs):
        model.train()
        order = torch.randperm(len(train), generator=generator).tolist()
        loss_sum, skipped = 0.0, 0
        for start in range(0, len(order), group_rows):
            rows = order[start : start + group_rows]
            micro_batches = []
            for offset in range(0, len(rows), neural.batch_size):
                part = rows[offset : offset + neural.batch_size]
                batch = pad_batch(
                    [sequences[i] for i in part],
                    tokenizer.pad_token_id,
                    8 if device == "cuda" else 1,
                )
                micro_batches.append(
                    ({k: v.to(device) for k, v in batch.items()}, bands[part].to(device))
                )
            use_awp = awp if epoch >= config.awp.start_epoch else None
            loss, stepped = optimizer_step(
                model, criterion, micro_batches, optimizer, scaler, amp,
                neural.max_grad_norm, use_awp,
            )
            loss_sum += loss * len(rows)
            if stepped:
                scheduler.step()
            else:
                skipped += 1
        logits = _infer(
            model, selection_sequences, tokenizer.pad_token_id, neural.batch_size, amp
        )
        predicted = expected_band(logits[:, 0], neural.head).numpy()
        mae = float(np.abs(predicted - truth).mean())
        if not math.isfinite(mae):
            raise FloatingPointError(f"fold {fold} epoch {epoch}: predictions are not finite")
        record = {
            "epoch": epoch,
            "train_loss": loss_sum / len(train),
            "selection_mae": mae,
            "skipped_steps": skipped,
        }
        history.append(record)
        logger.info("fold %d %s", fold, record)
        if mae < best:
            best, best_epoch = mae, epoch
            _save_weights(model, path / _WEIGHTS)
        elif epoch - best_epoch >= neural.early_stopping_patience:
            break

    model.backbone.config.save_pretrained(path / "backbone")
    tokenizer.save_pretrained(path / "tokenizer")
    sub_scores = config.losses.sub_score_weight > 0
    trained = [
        name for name in TARGETS
        if name == "overall" or (sub_scores and bool(train[name].notna().any()))
    ]
    manifest = {
        "sha256": sha256_file(path / _WEIGHTS),
        "fold": fold,
        "checkpoint_selection": neural.checkpoint_selection,
        "best_epoch": best_epoch,
        "best_selection_mae": best,
        "history": history,
        "trained_targets": trained,
        "train_rows_hash": _rows_hash(train),
        "selection_rows_hash": _rows_hash(selection),
        "n_train": len(train),
        "n_selection": len(selection),
        "n_train_at_max_length": sum(len(ids) >= neural.max_length for ids in sequences),
        "config": config.model_dump(mode="json"),
        "hardware": {"device": amp.hardware.device_name, "precision": amp.hardware.precision},
        "torch": torch.__version__,
    }
    save_json(manifest, path / _MANIFEST)
    return path


def _read_manifest(path: Path) -> dict[str, Any]:
    try:
        return json.loads((Path(path) / _MANIFEST).read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise CheckpointError(f"{path} has no manifest; the fold did not finish") from None


def load_checkpoint(path: Path) -> tuple[VeriScoreModel, Any, dict[str, Any]]:
    """Return (model in eval mode on the CPU, tokenizer, manifest) after checking the hash."""
    from safetensors.torch import load_file
    from transformers import AutoConfig, AutoTokenizer

    path = Path(path)
    manifest = _read_manifest(path)
    _raise_if_discarded(path, manifest)
    weights = path / _WEIGHTS
    if not weights.is_file() or sha256_file(weights) != manifest["sha256"]:
        raise CheckpointError(f"{weights} does not match the SHA-256 in its manifest")
    neural = NeuralConfig.model_validate(manifest["config"]["neural"])
    model = VeriScoreModel(neural, AutoConfig.from_pretrained(path / "backbone"))
    model.load_state_dict(load_file(str(weights)))
    tokenizer = AutoTokenizer.from_pretrained(path / "tokenizer")
    return model.eval(), tokenizer, manifest


class Checkpoint:
    """A fold model in memory, on the detected device. Architecture and input length are its own."""

    def __init__(self, path: Path, device: str = "auto", precision: str = "auto") -> None:
        self.model, self.tokenizer, manifest = load_checkpoint(path)
        self.neural = NeuralConfig.model_validate(manifest["config"]["neural"])
        self.sha256: str = manifest["sha256"]
        self._untrained = [
            i for i, name in enumerate(TARGETS) if name not in manifest["trained_targets"]
        ]
        self._amp = _Amp(detect_hardware(device, precision))
        self.model.to(self._amp.hardware.device)

    def predict(self, frame: pd.DataFrame, batch_size: int | None = None) -> NeuralPrediction:
        """Score ``frame`` in its own row order. Targets without training labels are NaN."""
        logits = _infer(
            self.model,
            _encode_frame(self.tokenizer, frame, self.neural.max_length),
            self.tokenizer.pad_token_id,
            batch_size or self.neural.batch_size,
            self._amp,
        )
        bands = expected_band(logits, self.neural.head).numpy().astype(float)
        probabilities = cumulative_probabilities(logits, self.neural.head).numpy().astype(float)
        bands[:, self._untrained] = np.nan
        probabilities[:, self._untrained] = np.nan
        return NeuralPrediction(bands, probabilities)


def predict(checkpoint: Path, frame: pd.DataFrame, config: ProjectConfig) -> NeuralPrediction:
    """Score with weights loaded from disk. ``config`` supplies device, precision, batch size."""
    loaded = Checkpoint(checkpoint, config.runtime.device, config.runtime.precision)
    return loaded.predict(frame, config.neural.batch_size)


def checkpoint_hash(path: Path) -> str | None:
    """Recorded SHA-256 of a finished checkpoint, or None if there is none."""
    try:
        return _read_manifest(path)["sha256"]
    except CheckpointError:
        return None


def _raise_if_discarded(path: Path, manifest: dict[str, Any]) -> None:
    if "scores_sha256" in manifest and not (path / _WEIGHTS).is_file():
        raise WeightsDiscardedError(f"{path}: the weights were not kept (neural.keep_checkpoints)")


def _discard_weights(
    path: Path, held_out: pd.DataFrame, fold: int, scores: NeuralPrediction
) -> None:
    """Save and register the held-out scores, then delete the weights."""
    ids = held_out["id"].astype(str).tolist()
    table = NeuralOOF(ids, np.full(len(ids), fold), scores.bands, scores.probabilities, [])
    _save_oof(table, path / _FOLD_SCORES)
    manifest = _read_manifest(path)
    manifest["held_out_rows_hash"] = _rows_hash(held_out)
    manifest["scores_sha256"] = sha256_file(path / _FOLD_SCORES)
    save_json(manifest, path / _MANIFEST)
    (path / _WEIGHTS).unlink()


def _saved_scores(path: Path, held_out: pd.DataFrame) -> NeuralPrediction | None:
    """Held-out scores of a fold whose weights were deleted, or None if they cannot be used."""
    manifest = _read_manifest(path)
    scores = path / _FOLD_SCORES
    if (
        "scores_sha256" not in manifest
        or manifest["held_out_rows_hash"] != _rows_hash(held_out)
        or not scores.is_file()
        or sha256_file(scores) != manifest["scores_sha256"]
    ):
        return None
    saved = load_oof(scores, held_out["id"].astype(str).tolist())
    return NeuralPrediction(saved.predictions, saved.probabilities)


def _same_training(
    path: Path, train: pd.DataFrame, selection: pd.DataFrame, config: ProjectConfig
) -> bool:
    """Whether a finished fold was trained with these settings on these rows."""
    try:
        manifest = _read_manifest(path)
    except CheckpointError:
        return False
    if (
        _select_settings(manifest["config"]) != _training_settings(config)
        or manifest["train_rows_hash"] != _rows_hash(train)
        or manifest["selection_rows_hash"] != _rows_hash(selection)
    ):
        logger.warning("%s was trained with other settings or rows; training it again", path)
        return False
    return True


def _weights_intact(path: Path) -> bool:
    weights = path / _WEIGHTS
    if not weights.is_file() or sha256_file(weights) != _read_manifest(path)["sha256"]:
        logger.warning("%s is missing or does not match its manifest; training it again", weights)
        return False
    return True


def run_dir(config: ProjectConfig, track: Track) -> Path:
    return Path(config.data.artifacts_dir) / "neural" / config.name / f"track_{track.lower()}"


def run_cv(
    frame: pd.DataFrame, folds: pd.DataFrame, config: ProjectConfig, track: Track
) -> NeuralOOF:
    """Train every fold, reload its best checkpoint and predict the held-out rows.

    With ``keep_checkpoints: false`` the weights are deleted as soon as those rows are scored.

    ``folds`` comes from ``load_or_create_folds`` and must have the row order of ``frame``.
    """
    frame = frame.reset_index(drop=True)
    ids = frame["id"].astype(str).tolist()
    if folds["id"].astype(str).tolist() != ids or set(folds["row_id_hash"]) != {row_id_hash(ids)}:
        raise ValueError("folds do not match the rows of the data")
    if detect_mode(frame, config.data.rubric_min_coverage) == "overall_only":
        frame[list(TARGETS[1:])] = np.nan
    fold_of, groups = folds["fold"].to_numpy(), folds["group"].to_numpy()
    out_dir = run_dir(config, track)

    predictions = np.full((len(frame), len(TARGETS)), np.nan)
    probabilities = np.full((len(frame), len(TARGETS), NUM_THRESHOLDS), np.nan)
    paths = []
    for fold in sorted(set(fold_of.tolist())):
        held_out = np.flatnonzero(fold_of == fold)
        training = np.flatnonzero(fold_of != fold)
        if config.neural.checkpoint_selection == "inner_val":
            fit, selected = inner_split(
                [ids[i] for i in training],
                frame["overall"].to_numpy()[training],
                groups[training],
                track,
                config.neural.inner_val_fraction,
                config.seed + fold,
            )
            fit, selected = training[fit], training[selected]
        else:
            fit, selected = training, held_out
        train, selection, scored = frame.iloc[fit], frame.iloc[selected], frame.iloc[held_out]
        path = out_dir / f"fold_{fold}"
        keep = config.neural.keep_checkpoints
        finished = _same_training(path, train, selection, config)
        result = _saved_scores(path, scored) if finished and not keep else None
        if result is not None:
            logger.info("fold %d is finished; reusing its saved scores", fold)
            # Left over if the previous run stopped just before deleting them.
            (path / _WEIGHTS).unlink(missing_ok=True)
        else:
            if finished and _weights_intact(path):
                logger.info("fold %d is finished; reusing %s", fold, path)
            else:
                path = train_fold(train, selection, config, fold, out_dir)
            result = predict(path, scored, config)
            if not keep:
                _discard_weights(path, scored, fold, result)
        predictions[held_out], probabilities[held_out] = result.bands, result.probabilities
        paths.append(path)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    oof = NeuralOOF(ids, fold_of, predictions, probabilities, paths)
    _save_oof(oof, out_dir / "oof.parquet")
    return oof


def _probability_columns() -> list[str]:
    return [f"prob_{name}_{k:02d}" for name in TARGETS for k in range(NUM_THRESHOLDS)]


def _save_oof(oof: NeuralOOF, path: Path) -> None:
    bands = pd.DataFrame(oof.predictions, columns=[f"pred_{name}" for name in TARGETS])
    flat = pd.DataFrame(
        oof.probabilities.reshape(len(oof.ids), -1), columns=_probability_columns()
    )
    keys = pd.DataFrame(
        {"id": oof.ids, "fold": oof.folds, "row_id_hash": row_id_hash(oof.ids)}
    )
    table = pd.concat([keys, bands, flat], axis=1)
    table.attrs = {"checkpoints": [p.name for p in oof.checkpoint_paths]}
    save_parquet(table, path)


def load_oof(path: Path, ids: Sequence[str] | None = None) -> NeuralOOF:
    """Read ``oof.parquet``. With ``ids``, require exactly those rows and return their order."""
    path = Path(path)
    table = load_parquet(path)
    digest = row_id_hash(table["id"])
    if set(table["row_id_hash"]) != {digest}:
        raise ValueError(f"{path} does not match its row-ID hash")
    checkpoints = [path.parent / name for name in table.attrs["checkpoints"]]
    if ids is not None:
        if row_id_hash(ids) != digest:
            raise ValueError(f"{path} was made for other rows")
        table = table.set_index("id").loc[[str(i) for i in ids]].reset_index()
    probabilities = table[_probability_columns()].to_numpy(dtype=float)
    return NeuralOOF(
        ids=table["id"].tolist(),
        folds=table["fold"].to_numpy(),
        predictions=table[[f"pred_{name}" for name in TARGETS]].to_numpy(dtype=float),
        probabilities=probabilities.reshape(-1, len(TARGETS), NUM_THRESHOLDS),
        checkpoint_paths=checkpoints,
    )
