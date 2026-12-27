"""Shared fixtures. The synthetic essays are placeholders for testing, not real IELTS data."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_CSV = ROOT / "data" / "sample_essays.csv"
TOPICS = ("recycling", "museum visits", "coffee exports", "bus travel", "housing costs")


@pytest.fixture
def repo_root() -> Path:
    return ROOT


@pytest.fixture
def tiny_frame() -> pd.DataFrame:
    rows = []
    for i in range(20):
        task1 = i % 2 == 0
        sub = 5.0 + (i % 5) * 0.5
        topic = TOPICS[i % 5]
        rows.append(
            {
                "ID": f"s{i:02d}",
                "prompt": f"The chart shows {topic}." if task1 else f"Should cities fund {topic}?",
                "image_description": "Sales rose from 10% to 25%." if task1 else "",
                # Distinct words per row, because ingestion drops near-duplicate essays.
                "essay": f"Overall, figure{i} rose to 25%. However, item{i} was low before. " * 3,
                "Overall": sub,
                "TR": sub,
                "CC": sub,
                "LR": sub,
                "GRA": sub,
            }
        )
    return pd.DataFrame(rows)


@pytest.fixture
def tiny_csv(tmp_path: Path, tiny_frame: pd.DataFrame) -> Path:
    path = tmp_path / "tiny.csv"
    tiny_frame.to_csv(path, index=False)
    return path


@pytest.fixture
def sample_csv() -> Path:
    if not SAMPLE_CSV.exists():
        pytest.skip("data/sample_essays.csv not provided")
    return SAMPLE_CSV
