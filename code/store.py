"""Load a spectrogram store written by spectrograms.py (index.csv + one .npy per recording)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def load_store(store: Path, query: str | None = None) -> tuple[pd.DataFrame, list[np.ndarray]]:
    """Return (index rows, list of 2-D images) in index order. `query` is a pandas query on index.csv."""
    store = Path(store)
    idx = pd.read_csv(store / "index.csv")
    if query:
        idx = idx.query(query)
    idx = idx.reset_index(drop=True)
    cache: dict[str, np.ndarray] = {}
    images = []
    for npy, k in zip(idx["npy"], idx["seg_idx"]):
        if npy not in cache:
            cache[npy] = np.load(store / npy)
        images.append(cache[npy][k])
    return idx, images
