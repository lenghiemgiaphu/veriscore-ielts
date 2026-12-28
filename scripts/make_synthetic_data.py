"""Write synthetic labelled rows to check that the pipeline runs. They are not essays."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def synthetic_frame(n_rows: int = 60, seed: int = 0, min_words: int = 0) -> pd.DataFrame:
    """Rows of made-up words whose band rises with length and vocabulary size.

    Essays shorter than ``min_words`` are repeated until they reach it.
    """
    rng = np.random.default_rng(seed)
    vocabulary = [f"{a}{b}{c}" for a in "bdfgklmnprst" for b in "aeiou" for c in ("lon", "tive")]
    rows = []
    for i in range(n_rows):
        band = 5.0 + 0.5 * (i % 7)
        count = int(80 + 40 * (band - 5) + rng.integers(0, 15))
        words = rng.choice(vocabulary[: int(20 + 25 * (band - 5))], count)
        sentences = [" ".join(words[j : j + 12]).capitalize() + "." for j in range(0, count, 12)]
        sentences *= max(1, -(-min_words // count))
        rows.append(
            {
                "id": f"r{i:02d}",
                "prompt": f"Should cities fund {vocabulary[i % 12 * 9]} {vocabulary[-1 - i % 12]}?",
                "image_description": "",
                "task_type": "task2",
                "essay": " ".join(sentences),
                "overall": band,
                **dict.fromkeys(("tr", "cc", "lr", "gra"), band),
            }
        )
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rows", type=int, default=60)
    parser.add_argument("--min-words", type=int, default=0, help="repeat shorter essays")
    args = parser.parse_args(argv)
    synthetic_frame(args.rows, min_words=args.min_words).to_csv(args.out, index=False)
    print(f"Wrote {args.rows} synthetic rows to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
