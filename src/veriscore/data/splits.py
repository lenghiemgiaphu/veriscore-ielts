"""Dual cross-validation: Track A (in-prompt) and Track B (cross-prompt), persisted once."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from veriscore.data.ingest import normalize_text
from veriscore.utils.io import load_parquet, row_id_hash, save_parquet

Track = Literal["A", "B"]
FOLD_COLUMNS: tuple[str, ...] = ("id", "fold", "group", "row_id_hash")


class FoldMismatchError(RuntimeError):
    """Persisted folds do not belong to the current data or split settings."""


def merge_rare_classes(bands: np.ndarray, min_count: int = 5) -> np.ndarray:
    """Labels for stratification only; targets are never altered.

    The rarest class is repeatedly merged into its nearest neighbouring band (ties go to the
    smaller neighbour, then the lower band) until every class has ``min_count`` rows or one class
    is left. Returned labels are integers ordered by band.
    """
    bands = np.asarray(bands, dtype=float)
    if not np.isfinite(bands).all():
        raise ValueError("bands must be finite")
    values, counts = np.unique(bands, return_counts=True)
    groups = [([float(v)], int(c)) for v, c in zip(values, counts, strict=True)]
    while len(groups) > 1:
        rarest = min(range(len(groups)), key=lambda i: (groups[i][1], i))
        members, count = groups[rarest]
        if count >= min_count:
            break
        options = []
        if rarest > 0:
            options.append((members[0] - groups[rarest - 1][0][-1], groups[rarest - 1][1], -1))
        if rarest < len(groups) - 1:
            options.append((groups[rarest + 1][0][0] - members[-1], groups[rarest + 1][1], 1))
        low = rarest + min(min(options)[2], 0)
        merged = (groups[low][0] + groups[low + 1][0], groups[low][1] + groups[low + 1][1])
        groups[low : low + 2] = [merged]
    label = {value: index for index, (members, _) in enumerate(groups) for value in members}
    return np.array([label[value] for value in bands.tolist()], dtype=int)


def cluster_prompts(
    prompts: pd.Series, threshold: float = 0.9, chunk_size: int = 512
) -> np.ndarray:
    """Cluster prompts after lower-casing and collapsing whitespace and punctuation.

    Clusters are connected components of the graph linking prompts whose character 3-5-gram
    TF-IDF cosine similarity is at least ``threshold``. Labels do not depend on row order.
    """
    if not 0 < threshold <= 1:
        raise ValueError("threshold must be in (0, 1]")
    normalized = [normalize_text(prompt) for prompt in prompts]
    unique = sorted(set(normalized))
    links: list[tuple[np.ndarray, np.ndarray]] = []
    if any(unique):
        vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
        matrix = vectorizer.fit_transform(unique).tocsr()
        transposed = matrix.T.tocsr()
        for start in range(0, len(unique), chunk_size):
            similarity = (matrix[start : start + chunk_size] @ transposed).tocoo()
            close = similarity.data >= threshold - 1e-9
            links.append((similarity.row[close] + start, similarity.col[close]))
    rows = np.concatenate([r for r, _ in links]) if links else np.empty(0, dtype=int)
    cols = np.concatenate([c for _, c in links]) if links else np.empty(0, dtype=int)
    shape = (len(unique), len(unique))
    graph = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=shape)
    _, components = connected_components(graph, directed=False)
    # Relabel by first appearance in sorted prompt order, independent of scipy internals.
    order: dict[int, int] = {}
    for component in components.tolist():
        order.setdefault(component, len(order))
    label = {text: order[c] for text, c in zip(unique, components.tolist(), strict=True)}
    return np.array([label[text] for text in normalized], dtype=int)


def make_folds(
    frame: pd.DataFrame,
    track: Track,
    n_splits: int = 5,
    seed: int = 42,
    rare_class_min: int = 5,
    similarity_threshold: float = 0.9,
) -> pd.DataFrame:
    """Return columns (id, fold, group, row_id_hash) in the row order of ``frame``.

    ``group`` is the prompt cluster on both tracks. Rows are split in ID order, so shuffling the
    input does not change any assignment.
    """
    if track not in ("A", "B"):
        raise ValueError(f"unknown track: {track!r}")
    if len(frame) < n_splits:
        raise ValueError(f"{len(frame)} row(s) cannot be split into {n_splits} folds")
    ids = frame["id"].astype(str)
    digest = row_id_hash(ids)
    order = np.argsort(ids.to_numpy(dtype=str), kind="stable")
    groups = cluster_prompts(frame["prompt"], similarity_threshold)
    strata = merge_rare_classes(frame["overall"].to_numpy(), max(rare_class_min, n_splits))

    if track == "A":
        splitter = StratifiedKFold(n_splits, shuffle=True, random_state=seed)
        splits = splitter.split(order, strata[order])
    else:
        n_groups = len(np.unique(groups))
        if n_groups < n_splits:
            raise ValueError(f"Track B needs at least {n_splits} prompt clusters, got {n_groups}")
        splitter = StratifiedGroupKFold(n_splits, shuffle=True, random_state=seed)
        splits = splitter.split(order, strata[order], groups[order])

    folds = np.full(len(frame), -1, dtype=int)
    for fold, (_, held_out) in enumerate(splits):
        folds[order[held_out]] = fold
    if set(folds.tolist()) != set(range(n_splits)):
        raise ValueError(f"Track {track} produced an empty fold; use fewer splits")
    return pd.DataFrame(
        {"id": ids.to_numpy(), "fold": folds, "group": groups, "row_id_hash": digest}
    )


def folds_path(artifacts_dir: Path, track: Track) -> Path:
    return Path(artifacts_dir) / f"folds_track_{track.lower()}.parquet"


def _inputs_hash(frame: pd.DataFrame) -> str:
    """Hash of everything a split depends on.

    IDs alone cannot tell two files apart when both use the row-index fallback.
    """
    rows = sorted(
        zip(
            frame["id"].astype(str),
            frame["prompt"].astype(str),
            frame["overall"].astype(float),
            strict=True,
        )
    )
    return hashlib.sha256(json.dumps(rows).encode("utf-8")).hexdigest()


def load_or_create_folds(
    frame: pd.DataFrame,
    track: Track,
    artifacts_dir: Path,
    *,
    n_splits: int = 5,
    seed: int = 42,
    rare_class_min: int = 5,
    similarity_threshold: float = 0.9,
) -> pd.DataFrame:
    """Persist to artifacts/folds_track_{a,b}.parquet; never regenerate silently.

    An existing file is reused only if its IDs, prompts, labels and split settings all match.
    """
    path = folds_path(artifacts_dir, track)
    settings: dict[str, Any] = {
        "track": track,
        "n_splits": n_splits,
        "seed": seed,
        "rare_class_min": rare_class_min,
        "similarity_threshold": similarity_threshold,
    }
    if not path.exists():
        folds = make_folds(frame, track, n_splits, seed, rare_class_min, similarity_threshold)
        folds.attrs = {"split_settings": settings, "inputs_hash": _inputs_hash(frame)}
        save_parquet(folds, path)
        return folds

    hint = f"Delete {path} only if you intend to start a new experiment with new folds."
    folds = load_parquet(path)
    if tuple(folds.columns) != FOLD_COLUMNS:
        raise FoldMismatchError(f"{path} has unexpected columns {list(folds.columns)}. {hint}")
    expected = row_id_hash(frame["id"])
    if set(folds["row_id_hash"]) != {expected} or row_id_hash(folds["id"]) != expected:
        raise FoldMismatchError(f"{path} was built for different row IDs. {hint}")
    saved = folds.attrs.get("split_settings")
    if saved != settings:
        raise FoldMismatchError(
            f"{path} was built with settings {saved}, not {settings}. {hint}"
        )
    if folds.attrs.get("inputs_hash") != _inputs_hash(frame):
        raise FoldMismatchError(f"{path} was built for other prompts or labels. {hint}")
    aligned = folds.set_index("id").loc[frame["id"].astype(str)].reset_index()
    return aligned[list(FOLD_COLUMNS)]
