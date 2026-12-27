"""Shared fixtures. The synthetic essays are placeholders for testing, not real IELTS data."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from scripts.make_synthetic_data import synthetic_frame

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


@pytest.fixture(scope="session")
def learnable_frame() -> pd.DataFrame:
    """60 synthetic labelled rows with a learnable signal. Not real essays."""
    return synthetic_frame()


@pytest.fixture
def tiny_encoder(tmp_path) -> Path:
    """Folder with a randomly initialized ModernBERT and a word-level tokenizer."""
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import ModernBertConfig, PreTrainedTokenizerFast

    from veriscore.models.neural import _load_backbone

    special = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
    words = ["Public", "transport", "is", "important", "city", "PROMPT", "IMAGE", "ESSAY"]
    raw = Tokenizer(
        models.WordLevel({w: i for i, w in enumerate(special + words)}, unk_token="[UNK]")
    )
    raw.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=raw, pad_token="[PAD]", unk_token="[UNK]", cls_token="[CLS]",
        sep_token="[SEP]", mask_token="[MASK]",
    )
    encoder = ModernBertConfig(
        vocab_size=13, hidden_size=16, num_hidden_layers=2, num_attention_heads=2,
        intermediate_size=24, max_position_embeddings=128, pad_token_id=0, cls_token_id=2,
        sep_token_id=3,
    )
    _load_backbone("", encoder).save_pretrained(tmp_path / "encoder")
    tokenizer.save_pretrained(tmp_path / "encoder")
    return tmp_path / "encoder"
