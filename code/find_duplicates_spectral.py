"""Find recordings shared between (or within) datasets, robust to resampling, gain, re-encoding and trimming.

Fingerprint (Haitsma & Kalker 2002 style): audio -> 4 kHz -> 33 log-spaced bands (60-1950 Hz), 64 ms
frames with a 4 ms hop -> one 32-bit word per frame from the signs of energy differences across
neighbouring bands and consecutive frames (a fixed filter cancels in these differences). Every 4th
word is indexed; all words of every file are looked up, so an offset that is not a multiple of the
index step still finds aligned frames. A pair whose frames agree at one consistent offset is a candidate, which is then verified by the bit error rate (BER) over
the overlapping frames. Unrelated audio gives BER ~ 0.5; copies give BER well below 0.35.

Input: one or more manifests with columns recording_id, file (absolute or project-relative), dataset.
    python code/find_duplicates_spectral.py data/kauh/manifest.csv data/icbhi/manifest.csv \
        data/asthma_v2/manifest.csv --out results/duplicates_cross_dataset.csv
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter, defaultdict
from math import gcd
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import resample_poly, stft

sys.path.insert(0, str(Path(__file__).resolve().parent))
from spectrograms import load_wav  # noqa: E402

PROJECT = Path(__file__).resolve().parents[1]
SR, NFFT, HOP = 4000, 256, 16
INDEX_STEP = 4
EDGES = np.geomspace(60, 1950, 34)
BER_MATCH = 0.30


def fingerprint(path: Path) -> tuple[np.ndarray, np.ndarray]:
    x, sr = load_wav(path)
    if sr != SR:
        g = gcd(sr, SR)
        x = resample_poly(x, SR // g, sr // g)
    x = x - x.mean()
    f, _, z = stft(x, fs=SR, window="hann", nperseg=NFFT, noverlap=NFFT - HOP, boundary=None, padded=False)
    p = np.abs(z) ** 2
    bands = np.stack([p[(f >= lo) & (f < hi)].sum(axis=0) for lo, hi in zip(EDGES[:-1], EDGES[1:])])  # 33 x T
    e = np.log(bands + 1e-12)
    d = (e[:-1, 1:] - e[1:, 1:]) - (e[:-1, :-1] - e[1:, :-1])   # 32 x (T-1)
    bits = (d > 0).astype(np.uint32)
    words = (bits << np.arange(32, dtype=np.uint32)[:, None]).sum(axis=0).astype(np.uint32)
    loud = bands.sum(axis=0)[1:]
    active = loud > np.percentile(loud, 10) * 0.5 if len(loud) else np.zeros(0, bool)
    return words, active


def ber(a: np.ndarray, b: np.ndarray) -> float:
    x = np.bitwise_xor(a, b)
    return float(np.unpackbits(x.view(np.uint8)).mean())


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("manifests", nargs="+", type=Path)
    ap.add_argument("--min-votes", type=int, default=8, help="frames agreeing at one offset to verify a pair")
    ap.add_argument("--within", action="store_true", help="also report pairs inside the same dataset")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)

    df = pd.concat([pd.read_csv(m) for m in args.manifests], ignore_index=True)
    if "exclude" in df:
        df = df[~df["exclude"].fillna(False).astype(bool)]
    df = df.drop_duplicates("recording_id").reset_index(drop=True)
    print(f"fingerprinting {len(df)} recordings ...", flush=True)
    fps, index = [], defaultdict(list)
    acts = []
    for i, f in enumerate(df["file"]):
        p = Path(f) if Path(f).is_absolute() else PROJECT / f
        w, act = fingerprint(p)
        fps.append(w)
        acts.append(act)
        for t in np.flatnonzero(act[::INDEX_STEP]) * INDEX_STEP:
            index[int(w[t])].append((i, int(t)))
        if (i + 1) % 300 == 0:
            print(f"  {i + 1}/{len(df)}", flush=True)
    # very common words (e.g. from stationary noise) carry no identity
    print(f"{len(index)} distinct indexed words", flush=True)

    ds = df["dataset"].to_numpy()
    votes: dict[tuple[int, int], Counter] = defaultdict(Counter)
    for i, (w, act) in enumerate(zip(fps, acts)):        # query every frame of every file
        for ti in np.flatnonzero(act):
            occ = index.get(int(w[ti]))
            if not occ or len(occ) > 50:
                continue
            for j, tj in occ:
                if j <= i or (not args.within and ds[i] == ds[j]):
                    continue
                votes[(i, j)][tj - ti] += 1                # offset of j relative to i

    rows = []
    for (i, j), c in votes.items():
        off, n = c.most_common(1)[0]
        if n < args.min_votes:
            continue
        a, b = fps[i], fps[j]
        s_a, s_b = max(0, -off), max(0, off)
        L = min(len(a) - s_a, len(b) - s_b)
        if L < 120:                      # at least 0.5 s of overlap
            continue
        e = ber(a[s_a:s_a + L], b[s_b:s_b + L])
        rows.append({"rec_a": df.at[i, "recording_id"], "dataset_a": ds[i], "rec_b": df.at[j, "recording_id"],
                     "dataset_b": ds[j], "offset_s": off * HOP / SR, "overlap_s": round(L * HOP / SR, 2),
                     "frac_of_shorter": round(L / min(len(a), len(b)), 3), "votes": n, "ber": round(e, 3),
                     "match": e < BER_MATCH})
    out = pd.DataFrame(rows).sort_values("ber") if rows else pd.DataFrame(
        columns=["rec_a", "dataset_a", "rec_b", "dataset_b", "offset_s", "overlap_s", "frac_of_shorter", "votes", "ber", "match"])
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(args.out, index=False)
    m = out[out["match"]] if len(out) else out
    print(f"{len(out)} candidate pairs verified, {len(m)} matches (BER < {BER_MATCH})")
    if len(m):
        print(m.groupby(["dataset_a", "dataset_b"]).size().to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
