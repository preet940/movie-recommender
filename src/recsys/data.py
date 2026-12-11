from __future__ import annotations
from pathlib import Path

import pandas as pd


def load_ratings(path: str | Path) -> pd.DataFrame:
    """Load MovieLens 1M ratings into a DataFrame."""
    df = pd.read_csv(
        path,
        sep="::",
        engine="python",
        header=None,
        names=["user_id", "item_id", "rating", "timestamp"],
    )
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="s")
    return df