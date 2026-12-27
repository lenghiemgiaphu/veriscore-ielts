r"""CSV ingestion, validation, deduplication and the input data contract.

Band rounding convention used by this dataset (applied to the four writing criteria):

.. math:: R(m) = \lfloor 2m + 0.5 \rfloor / 2, \qquad m = \tfrac14(TR + CC + LR + GRA)

Near-duplicates are found with exact Jaccard similarity over word 3-gram sets,
:math:`J(a,b) = |S_a \cap S_b| / |S_a \cup S_b|`, computed from sparse matrix products.
"""

from __future__ import annotations

import logging
import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer

logger = logging.getLogger(__name__)

REQUIRED_COLUMNS: tuple[str, ...] = ("prompt", "essay", "overall")
OPTIONAL_COLUMNS: tuple[str, ...] = ("id", "image_description", "task_type")
# Below this many essays, results only show that the code runs.
SMALL_SAMPLE = 100
RUBRIC_COLUMNS: tuple[str, ...] = ("tr", "cc", "lr", "gra")
CANONICAL_COLUMNS: tuple[str, ...] = (
    "id", "task_type", "prompt", "image_description", "essay", "overall", *RUBRIC_COLUMNS,
)
COLUMN_ALIASES: dict[str, str] = {
    "essay_id": "id",
    "question": "prompt",
    "img_desc": "image_description",
    "text": "essay",
    "overall_score": "overall",
    "score": "overall",
    "band": "overall",
}
RubricMode = Literal["full_rubric", "overall_only"]
TaskType = Literal["task1", "task2"]

_MISSING = frozenset({"", "nan", "na", "n/a", "none", "null"})
_SHINGLE_WORDS = 3

_VISUAL = (
    r"(?:charts?|graphs?|diagrams?|maps?|tables?|plans?|pictures?|figures?|flow\s?charts?|process)"
)
# A bare "process" or "table" also occurs in Task 2 prompts, so a visual noun only counts next to
# wording that points at a figure.
_TASK1_CUES = re.compile(
    rf"\bsummari[sz]e\b.*\b(?:information|{_VISUAL})\b"
    rf"|\b(?:the|these|this|following)\s+(?:[\w-]+\s+){{0,3}}?{_VISUAL}\s+(?:below|above)\b"
    r"|\b(?:the|these|this|following)\s+(?:[\w-]+\s+){0,3}?"
    r"(?:charts?|graphs?|diagrams?|maps?|tables?|plans?|pictures?|figures?|flow\s?charts?)\s+"
    r"(?:shows?|illustrates?|compares?|depicts?|describes?|presents?|gives?|provides?)\b",
    re.IGNORECASE | re.DOTALL,
)


class DataValidationError(ValueError):
    """The CSV breaks the data contract. ``issues`` lists every offending cell."""

    def __init__(self, issues: Sequence[RowIssue]) -> None:
        self.issues = list(issues)
        shown = "\n".join(
            f"  row {i.row} (id={i.id!r}) {i.column}: {i.code} {i.detail}".rstrip()
            for i in self.issues[:20]
        )
        extra = len(self.issues) - 20
        more = f"\n  ... and {extra} more" if extra > 0 else ""
        super().__init__(f"{len(self.issues)} invalid value(s) in the input:\n{shown}{more}")


@dataclass(frozen=True)
class RowIssue:
    row: int  # zero-based data row, header excluded
    id: str
    column: str
    code: str
    detail: str = ""


@dataclass(frozen=True)
class DuplicatePair:
    dropped_id: str
    kept_id: str
    kind: Literal["exact", "near"]
    similarity: float
    label_conflict: bool


@dataclass(frozen=True)
class PreparedData:
    """Canonical columns plus everything wrong with them. Invalid bands are NaN in ``frame``."""

    frame: pd.DataFrame
    issues: list[RowIssue]
    ignored_columns: list[str]


@dataclass(frozen=True)
class Dataset:
    frame: pd.DataFrame
    mode: RubricMode
    duplicates: tuple[DuplicatePair, ...] = ()


def normalize_text(text: str) -> str:
    """NFKC, case-fold, and collapse punctuation and whitespace runs to single spaces."""
    folded = unicodedata.normalize("NFKC", text).casefold()
    return " ".join(re.sub(r"[\W_]+", " ", folded).split())


def normalize_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Strip, lower-case, replace whitespace runs with underscores, then resolve aliases."""
    sources: dict[str, list[str]] = {}
    names = []
    for column in frame.columns:
        name = re.sub(r"\s+", "_", str(column).strip().lower())
        name = COLUMN_ALIASES.get(name, name)
        names.append(name)
        sources.setdefault(name, []).append(str(column))
    collisions = {name: cols for name, cols in sources.items() if len(cols) > 1}
    if collisions:
        raise ValueError(f"columns collide after normalization: {collisions}")
    renamed = frame.copy()
    renamed.columns = names
    return renamed


def infer_task_type(prompt: str, image_description: str) -> TaskType:
    """Task 1 if there is an image description or the prompt points at a figure to describe."""
    if image_description.strip() or _TASK1_CUES.search(prompt):
        return "task1"
    return "task2"


def _read_one(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"input CSV not found: {path}")
    try:
        frame = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    except UnicodeDecodeError as error:
        raise ValueError(f"{path} is not valid UTF-8; re-export it as UTF-8") from error
    except pd.errors.EmptyDataError as error:
        raise ValueError(f"{path} is empty") from error
    if not isinstance(frame.index, pd.RangeIndex):
        raise ValueError(f"{path} has rows with more fields than the header")
    return normalize_columns(frame)


def read_csv(paths: Path | Sequence[Path]) -> pd.DataFrame:
    """Read one or more CSVs as text with normalized column names.

    With several files, IDs become ``<file stem>:<id>`` because separate exports usually
    restart their numbering.
    """
    paths = [Path(paths)] if isinstance(paths, (str, Path)) else [Path(p) for p in paths]
    if not paths:
        raise ValueError("no input CSV given")
    if len(paths) == 1:
        return _read_one(paths[0])
    if len({p.stem for p in paths}) != len(paths):
        raise ValueError("input CSVs need distinct file names to build unique row IDs")
    parts = []
    for path in paths:
        part = _read_one(path)
        ids = part["id"] if "id" in part else pd.Series(range(len(part)), index=part.index)
        # A blank ID stays blank so that validation still reports it.
        part["id"] = [f"{path.stem}:{i}" if str(i).strip() else "" for i in ids]
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def _text_column(frame: pd.DataFrame, name: str) -> pd.Series:
    if name not in frame:
        return pd.Series("", index=frame.index, dtype=object)
    return frame[name].fillna("").astype(str)


def _is_missing(text: pd.Series) -> pd.Series:
    return text.str.strip().str.casefold().isin(_MISSING)


def prepare_frame(raw: pd.DataFrame, require_target: bool = True) -> PreparedData:
    """Coerce normalized columns to the canonical schema and collect every contract violation."""
    required = REQUIRED_COLUMNS if require_target else REQUIRED_COLUMNS[:2]
    absent = [name for name in required if name not in raw]
    if absent:
        raise ValueError(f"missing required column(s) {absent}; found {list(raw.columns)}")
    if raw.empty:
        raise ValueError("the input has no rows")

    raw = raw.reset_index(drop=True)
    frame = pd.DataFrame(index=raw.index)
    flagged: list[tuple[int, str, str, str]] = []

    if "id" in raw:
        frame["id"] = _text_column(raw, "id").str.strip()
        for row in np.flatnonzero(frame["id"] == ""):
            flagged.append((int(row), "id", "missing", ""))
        repeated = frame["id"].duplicated(keep=False) & (frame["id"] != "")
        for row in np.flatnonzero(repeated):
            flagged.append((int(row), "id", "duplicate_id", ""))
    else:
        frame["id"] = [str(i) for i in range(len(raw))]

    for name in ("prompt", "image_description", "essay"):
        text = _text_column(raw, name)
        frame[name] = text.mask(_is_missing(text), "")
    for name in ("prompt", "essay"):
        for row in np.flatnonzero(frame[name] == ""):
            flagged.append((int(row), name, "missing", ""))

    for name in ("overall", *RUBRIC_COLUMNS):
        text = _text_column(raw, name)
        missing = _is_missing(text)
        values = pd.to_numeric(text.mask(missing), errors="coerce").astype(float)
        valid = values.between(1.0, 9.0) & (values * 2 % 1 == 0)
        frame[name] = values.where(valid)
        for row in np.flatnonzero(~missing & ~valid):
            flagged.append((int(row), name, "invalid_band", repr(text.iloc[row])))
        if name == "overall" and require_target:
            for row in np.flatnonzero(missing):
                flagged.append((int(row), name, "missing", ""))

    given = _text_column(raw, "task_type")
    compact = given.str.casefold().str.replace(r"[\s_-]+", "", regex=True)
    known = compact.map({"task1": "task1", "1": "task1", "task2": "task2", "2": "task2"})
    inferred = [
        infer_task_type(p, d)
        for p, d in zip(frame["prompt"], frame["image_description"], strict=True)
    ]
    frame["task_type"] = known.where(known.notna(), pd.Series(inferred, index=frame.index))
    for row in np.flatnonzero(known.isna() & ~_is_missing(given)):
        flagged.append((int(row), "task_type", "unknown_task_type", repr(given.iloc[row])))

    issues = [
        RowIssue(row, str(frame["id"].iloc[row]), column, code, detail)
        for row, column, code, detail in sorted(flagged)
    ]
    ignored = [str(name) for name in raw.columns if name not in CANONICAL_COLUMNS]
    return PreparedData(frame[list(CANONICAL_COLUMNS)], issues, ignored)


def detect_mode(frame: pd.DataFrame, min_coverage: float = 0.5) -> RubricMode:
    """Full rubric mode when at least ``min_coverage`` of rows have all four sub-scores."""
    complete = frame[list(RUBRIC_COLUMNS)].notna().all(axis=1).mean()
    return "full_rubric" if complete >= min_coverage else "overall_only"


def _shingles(normalized: str) -> set[str]:
    words = normalized.split()
    if not words:
        return set()
    last = max(1, len(words) - _SHINGLE_WORDS + 1)
    return {" ".join(words[i : i + _SHINGLE_WORDS]) for i in range(last)}


def find_duplicates(
    frame: pd.DataFrame, threshold: float = 0.85, chunk_size: int = 512
) -> tuple[DuplicatePair, ...]:
    """Rows to drop so that no two remaining essays reach ``threshold`` similarity.

    Rows are scanned in order and dropped only when similar to an already *kept* row, so chains
    of gradually different essays are not collapsed into one.
    """
    if not 0 < threshold <= 1:
        raise ValueError("threshold must be in (0, 1]")
    texts = [normalize_text(essay) for essay in frame["essay"]]
    if not any(texts):
        return ()
    matrix = CountVectorizer(analyzer=_shingles, dtype=np.int32).fit_transform(texts).tocsr()
    sizes = np.asarray(matrix.sum(axis=1)).ravel()
    transposed = matrix.T.tocsr()
    ids, overall = frame["id"].tolist(), frame["overall"].to_numpy(dtype=float)

    kept = np.ones(len(texts), dtype=bool)
    pairs: list[DuplicatePair] = []
    for start in range(0, len(texts), chunk_size):
        shared = (matrix[start : start + chunk_size] @ transposed).tocsr()
        for offset in range(shared.shape[0]):
            row = start + offset
            span = slice(shared.indptr[offset], shared.indptr[offset + 1])
            others, common = shared.indices[span], shared.data[span]
            mask = (others < row) & kept[others]
            others, common = others[mask], common[mask]
            if not len(others):
                continue
            similarity = common / (sizes[row] + sizes[others] - common)
            # Highest similarity wins; ties go to the earliest row.
            best = np.lexsort((others, -similarity))[0]
            if similarity[best] < threshold:
                continue
            other = int(others[best])
            kept[row] = False
            pairs.append(
                DuplicatePair(
                    dropped_id=ids[row],
                    kept_id=ids[other],
                    kind="exact" if texts[row] == texts[other] else "near",
                    similarity=round(float(similarity[best]), 4),
                    label_conflict=bool(
                        np.isfinite(overall[[row, other]]).all() and overall[row] != overall[other]
                    ),
                )
            )
    return tuple(pairs)


def load_dataset(
    path: Path | Sequence[Path],
    *,
    near_duplicate_threshold: float | None = 0.85,
    rubric_min_coverage: float = 0.5,
    require_target: bool = True,
) -> Dataset:
    """Read, normalize, validate and deduplicate one or more CSVs.

    `overall` must lie in [1, 9] on 0.5 steps. A missing `id` falls back to a materialized
    row-index column (never `df[pd.RangeIndex]`). Missing sub-scores stay NaN and are masked
    downstream. Deduplication happens here, before any split can be made; pass
    ``near_duplicate_threshold=None`` for unlabeled test files, where every row needs a score.
    """
    prepared = prepare_frame(read_csv(path), require_target=require_target)
    if prepared.issues:
        raise DataValidationError(prepared.issues)
    frame, duplicates = prepared.frame, ()
    if near_duplicate_threshold is not None:
        duplicates = find_duplicates(frame, near_duplicate_threshold)
        dropped = {pair.dropped_id for pair in duplicates}
        frame = frame[~frame["id"].isin(dropped)].reset_index(drop=True)
        if dropped:
            logger.warning("dropped %d duplicate essay(s) before splitting", len(dropped))
    return Dataset(frame, detect_mode(frame, rubric_min_coverage), duplicates)
