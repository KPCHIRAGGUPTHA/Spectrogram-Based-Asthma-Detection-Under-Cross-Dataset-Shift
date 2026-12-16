"""Compute fixed-length log-spectrogram segments from one or more manifests.

Output is the *raw* log-power image in absolute dB (10*log10(power + 1e-15)), with NO per-image or
per-dataset normalisation (no ref=max, no min-max, no z-score). That is deliberate: intensity
standardisation is the harmonization method under study and must be applied as a separate,
switchable step, otherwise every baseline would silently include a harmonization.

Writes to --out:
    <recording_id>.npy   float32 array (n_segments, n_freq, n_frames)
    index.csv            one row per segment, with patient_id and labels carried from the manifest
    config.json          all parameters, for the methods section and reproducibility
    preview/*.png        (optional) fixed-dB-range images for visual checks

Usage:
    python code/spectrograms.py data/kauh/manifest.csv --rep logmel --out features/kauh_logmel
    python code/spectrograms.py data/kauh/manifest.csv --rep stft   --out features/kauh_stft --preview 6
"""

from __future__ import annotations

import argparse
import json
import sys
import wave
from math import gcd
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import resample_poly, stft, butter, sosfiltfilt

PROJECT = Path(__file__).resolve().parents[1]
EPS = 1e-15   # -150 dB; 16-bit quantisation floor is about -125..-141 dB here, so this never clips real data


def load_wav(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path)) as w:
        sr, ch, sw, n = w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()
        raw = w.readframes(n)
    if sw == 2:
        x = np.frombuffer(raw, dtype=np.int16).astype(np.float64) / 32768.0
    elif sw == 4:
        x = np.frombuffer(raw, dtype=np.int32).astype(np.float64) / 2147483648.0
    elif sw == 3:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        v = (b[:, 0].astype(np.int32) | (b[:, 1].astype(np.int32) << 8) | (b[:, 2].astype(np.int32) << 16))
        x = np.where(v & 0x800000, v - 0x1000000, v).astype(np.float64) / 8388608.0
    else:
        raise ValueError(f"{path}: unsupported sample width {sw}")
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    return x, sr


def resample(x: np.ndarray, sr: int, target: int) -> np.ndarray:
    if sr == target:
        return x
    g = gcd(sr, target)
    return resample_poly(x, target // g, sr // g)


def mel_filterbank(sr: int, n_fft: int, n_mels: int, fmin: float, fmax: float) -> np.ndarray:
    """HTK-mel triangular filters, each normalised to unit area. Shape (n_mels, n_fft//2+1)."""
    hz2mel = lambda f: 2595.0 * np.log10(1.0 + f / 700.0)
    mel2hz = lambda m: 700.0 * (10.0 ** (m / 2595.0) - 1.0)
    freqs = np.linspace(0, sr / 2, n_fft // 2 + 1)
    edges = mel2hz(np.linspace(hz2mel(fmin), hz2mel(fmax), n_mels + 2))
    fb = np.zeros((n_mels, len(freqs)))
    for i in range(n_mels):
        lo, c, hi = edges[i], edges[i + 1], edges[i + 2]
        up = (freqs - lo) / (c - lo)
        down = (hi - freqs) / (hi - c)
        fb[i] = np.maximum(0, np.minimum(up, down))
    area = fb.sum(axis=1, keepdims=True)
    if (area == 0).any():
        raise ValueError("Empty mel band: lower --n-mels or raise --n-fft for this sample rate")
    return fb / area


def power_spec(x: np.ndarray, sr: int, n_fft: int, hop: int) -> np.ndarray:
    _, _, z = stft(x, fs=sr, window="hann", nperseg=n_fft, noverlap=n_fft - hop,
                   boundary=None, padded=False)
    return np.abs(z) ** 2


def segment(x: np.ndarray, seg: int, hop: int, pad_short: bool) -> list[tuple[int, np.ndarray]]:
    if len(x) < seg:
        return [(0, np.pad(x, (0, seg - len(x))))] if pad_short else []
    starts = range(0, len(x) - seg + 1, hop)
    return [(s, x[s:s + seg]) for s in starts]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("manifests", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--rep", choices=["logmel", "stft"], default="logmel")
    ap.add_argument("--sr", type=int, default=4000, help="common sample rate (KAUH is 4 kHz)")
    ap.add_argument("--band", type=float, nargs=2, metavar=("LO", "HI"),
                    help="optional zero-phase Butterworth band-pass in Hz before the STFT")
    ap.add_argument("--n-fft", type=int, default=256)
    ap.add_argument("--hop", type=int, default=64, help="STFT hop in samples")
    ap.add_argument("--n-mels", type=int, default=64)
    ap.add_argument("--fmin", type=float, default=20.0)
    ap.add_argument("--fmax", type=float, help="default: sr/2")
    ap.add_argument("--seg-sec", type=float, default=5.0, help="KAUH minimum duration is 5.0 s")
    ap.add_argument("--seg-hop-sec", type=float, default=2.5)
    ap.add_argument("--pad-short", action="store_true", help="zero-pad recordings shorter than one segment")
    ap.add_argument("--include-excluded", action="store_true", help="also process rows with exclude=True")
    ap.add_argument("--preview", type=int, default=0, help="save PNGs for this many recordings")
    args = ap.parse_args(argv)

    fmax = args.fmax or args.sr / 2
    frames = []
    for m in args.manifests:
        d = pd.read_csv(m)
        if "exclude" in d and not args.include_excluded:
            d = d[~d["exclude"].astype(bool)]
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    if df["recording_id"].duplicated().any():
        raise SystemExit("recording_id must be unique across manifests")

    args.out.mkdir(parents=True, exist_ok=True)
    fb = mel_filterbank(args.sr, args.n_fft, args.n_mels, args.fmin, fmax) if args.rep == "logmel" else None
    sos = butter(4, args.band, btype="bandpass", fs=args.sr, output="sos") if args.band else None
    seg_len, seg_hop = round(args.seg_sec * args.sr), round(args.seg_hop_sec * args.sr)
    carry = [c for c in df.columns if c not in ("file", "md5", "exclude", "exclude_reason")]

    rows, skipped, shape = [], [], None
    for _, r in df.iterrows():
        p = Path(r["file"]) if Path(r["file"]).is_absolute() else PROJECT / r["file"]
        x, sr = load_wav(p)
        x = resample(x, sr, args.sr)
        x = x - x.mean()
        if sos is not None:
            x = sosfiltfilt(sos, x)
        segs = segment(x, seg_len, seg_hop, args.pad_short)
        if not segs:
            skipped.append(r["recording_id"])
            continue
        imgs = []
        for _, s in segs:
            pw = power_spec(s, args.sr, args.n_fft, args.hop)
            if fb is not None:
                pw = fb @ pw
            imgs.append(10.0 * np.log10(pw + EPS))
        arr = np.stack(imgs).astype(np.float32)
        shape = arr.shape[1:]
        np.save(args.out / f"{r['recording_id']}.npy", arr)
        for k, (start, _) in enumerate(segs):
            row = {c: r[c] for c in carry}
            row.update({"segment_id": f"{r['recording_id']}_s{k:02d}", "seg_idx": k,
                        "start_s": round(start / args.sr, 3), "npy": f"{r['recording_id']}.npy"})
            rows.append(row)

    idx = pd.DataFrame(rows)
    idx.to_csv(args.out / "index.csv", index=False)

    freq_axis = (np.linspace(0, args.sr / 2, args.n_fft // 2 + 1) if fb is None else None)
    cfg = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    cfg.update({"fmax": fmax, "image_shape_freq_time": list(shape) if shape else None,
                "frame_ms": 1000 * args.hop / args.sr, "window_ms": 1000 * args.n_fft / args.sr,
                "db": "10*log10(power+1e-15), absolute (no ref, no normalisation)",
                "n_recordings": int(idx["recording_id"].nunique()), "n_segments": len(idx),
                "skipped_too_short": skipped})
    if freq_axis is not None:
        cfg["stft_bin_hz"] = float(freq_axis[1])
    (args.out / "config.json").write_text(json.dumps(cfg, indent=2, default=str))

    print(f"{cfg['n_recordings']} recordings -> {len(idx)} segments of shape {shape} (freq x time) in {args.out}")
    print("Segments per recording: min %d, max %d" % tuple(idx.groupby("recording_id").size().agg(["min", "max"])))
    if skipped:
        print(f"Skipped {len(skipped)} recordings shorter than {args.seg_sec}s: {skipped}")

    if args.preview:
        save_previews(args.out, idx, args.preview)
    return 0


def save_previews(out: Path, idx: pd.DataFrame, n: int) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    first = idx[idx["seg_idx"] == 0]
    if "patient_id" in first and "filter_mode" in first:
        # Show all filter modes of the same patients side by side: the device shift is visible directly.
        pats = first["patient_id"].drop_duplicates().sample(min(n, first["patient_id"].nunique()), random_state=0)
        groups = [first[first["patient_id"] == p] for p in pats]
    else:
        groups = [first.sample(min(n, len(first)), random_state=0)]
    allv = np.concatenate([np.load(out / f).ravel() for f in first["npy"].head(50)])
    vmin, vmax = np.percentile(allv, [1, 99.5])   # one fixed range for all previews, display only
    (out / "preview").mkdir(exist_ok=True)
    for g in groups:
        fig, axes = plt.subplots(1, len(g), figsize=(4 * len(g), 3), squeeze=False)
        for ax, (_, r) in zip(axes[0], g.iterrows()):
            ax.imshow(np.load(out / r["npy"])[0], origin="lower", aspect="auto", vmin=vmin, vmax=vmax, cmap="magma")
            ax.set_title(f"{r['recording_id']}  {r.get('diagnosis', '')}", fontsize=8)
            ax.set_xticks([]); ax.set_yticks([])
        fig.tight_layout()
        name = g["patient_id"].iloc[0] if "patient_id" in g else "sample"
        fig.savefig(out / "preview" / f"{name}.png", dpi=110)
        plt.close(fig)
    print(f"Previews (common dB range {vmin:.1f}..{vmax:.1f}) -> {out / 'preview'}")


if __name__ == "__main__":
    sys.exit(main())
