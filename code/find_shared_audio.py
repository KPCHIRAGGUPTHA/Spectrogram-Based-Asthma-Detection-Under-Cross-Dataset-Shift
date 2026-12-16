"""Find recordings that share stretches of identical audio samples (copies, trimmed copies).

Content-defined anchors: every 64-sample window is hashed, and windows whose hash falls in a fixed
1/32 subset are kept as anchors. A copy, even trimmed or offset, keeps the same anchors, so two files
sharing many anchors share audio. This finds bit-exact overlap only: a resampled, re-encoded or
gain-changed copy will not match (cross-dataset checks need a spectral fingerprint on top of this).

Usage:
    python code/find_shared_audio.py data/kauh/manifest.csv --out data/kauh/shared_audio.csv
"""

from __future__ import annotations

import argparse
import sys
import wave
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
WIN = 64
KEEP_MOD = 32
RNG_WEIGHTS = np.random.default_rng(0).integers(1, 2**62, size=WIN, dtype=np.int64)


def read_int(path: Path) -> np.ndarray:
    with wave.open(str(path)) as w:
        if w.getsampwidth() != 2:
            raise ValueError(f"{path}: only 16-bit PCM supported")
        x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
        if w.getnchannels() > 1:
            x = x.reshape(-1, w.getnchannels())[:, 0]
    return x.astype(np.int64)


def anchors(x: np.ndarray) -> set[int]:
    if len(x) < WIN:
        return set()
    win = np.lib.stride_tricks.sliding_window_view(x, WIN)
    active = win.std(axis=1) > 8          # ignore near-silent windows (would collide trivially)
    h = win @ RNG_WEIGHTS                  # int64 wrap-around is fine for hashing
    keep = active & ((h % KEEP_MOD) == 0)
    return set(h[keep].tolist())


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("manifest", type=Path)
    ap.add_argument("--min-shared", type=float, default=0.05,
                    help="report pairs sharing at least this fraction of the smaller file's anchors")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)

    df = pd.read_csv(args.manifest)
    sets, index = {}, defaultdict(list)
    for rid, f in zip(df["recording_id"], df["file"]):
        p = Path(f) if Path(f).is_absolute() else PROJECT / f
        sets[rid] = anchors(read_int(p))
        for a in sets[rid]:
            index[a].append(rid)

    counts = defaultdict(int)
    for rids in index.values():
        if len(rids) > 1:
            for a, b in combinations(sorted(set(rids)), 2):
                counts[(a, b)] += 1

    meta = df.set_index("recording_id")
    rows = []
    for (a, b), n in counts.items():
        frac = n / max(1, min(len(sets[a]), len(sets[b])))
        if frac >= args.min_shared:
            rows.append({
                "rec_a": a, "rec_b": b, "shared_fraction": round(frac, 3),
                "same_patient": meta.at[a, "patient_id"] == meta.at[b, "patient_id"],
                "diag_a": meta.at[a, "diagnosis"], "diag_b": meta.at[b, "diagnosis"],
                "dur_a": meta.at[a, "duration_s"], "dur_b": meta.at[b, "duration_s"],
            })
    out = pd.DataFrame(rows, columns=["rec_a", "rec_b", "shared_fraction", "same_patient",
                                      "diag_a", "diag_b", "dur_a", "dur_b"])
    out = out.sort_values("shared_fraction", ascending=False)
    if args.out:
        out.to_csv(args.out, index=False)
    print(out.to_string(index=False) if len(out) else "No shared audio found.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
