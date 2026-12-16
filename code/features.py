"""Texture (LBP, GLCM) and frozen-CNN features from harmonized spectrogram images.

All extractors read the harmonized image through Harmonizer.to_unit(), i.e. a FIXED range per method,
so no per-image contrast stretch is added after harmonization.

Feature sets (per 64 x 309 log-mel image)
  lbp   uniform LBP (P=8, R=1; 59 bins) + rotation-invariant uniform LBP (P=16, R=2; 18 bins), as
        normalised histograms in 4 equal frequency stripes (low -> high)          4 x 77 = 308 dims
  glcm  32 grey levels; offsets d in {1, 2, 4} along time, frequency and both diagonals; symmetric,
        normalised; contrast, dissimilarity, homogeneity, energy, correlation, entropy  72 dims
  cnn   ImageNet ResNet18, frozen, global-average-pooled penultimate layer       512 dims

CLI (fits each harmonizer on the --fit-query subset, extracts features for ALL segments):
    python code/features.py features/kauh_logmel --methods none band_landmark \
        --fit-query "filter_mode == 'bell'" --out features/kauh_logmel/feat_fit-bell
Only use --fit-query subsets that are inside the training data of the experiment you run afterwards.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

# Keep pretrained weights inside the project (models/torch_hub), not in the user's C: profile cache.
os.environ.setdefault("TORCH_HOME", str(Path(__file__).resolve().parents[1] / "models" / "torch_hub"))

sys.path.insert(0, str(Path(__file__).resolve().parent))
from harmonize import METHODS, Harmonizer  # noqa: E402
from store import load_store  # noqa: E402

# ------------------------------------------------------------------------------------------- LBP
_LUT_CACHE: dict = {}


def _lbp_lut(P: int, mode: str) -> tuple[np.ndarray, int]:
    key = (P, mode)
    if key in _LUT_CACHE:
        return _LUT_CACHE[key]
    codes = np.arange(2 ** P)
    bits = (codes[:, None] >> np.arange(P)) & 1
    trans = np.abs(bits - np.roll(bits, 1, axis=1)).sum(axis=1)
    uniform = trans <= 2
    if mode == "uniform":                      # every uniform pattern its own bin, rest share one
        lut = np.full(2 ** P, -1)
        lut[uniform] = np.arange(uniform.sum())
        n_bins = int(uniform.sum()) + 1
        lut[~uniform] = n_bins - 1
    elif mode == "riu2":                       # rotation invariant: number of 1s if uniform, else P+1
        lut = np.where(uniform, bits.sum(axis=1), P + 1)
        n_bins = P + 2
    else:
        raise ValueError(mode)
    _LUT_CACHE[key] = (lut, n_bins)
    return lut, n_bins


def lbp_codes(img: np.ndarray, P: int, R: float, mode: str) -> tuple[np.ndarray, int]:
    """LBP with bilinearly interpolated circular neighbours (Ojala et al. 2002). Border = edge padding."""
    pad = int(np.ceil(R)) + 1
    g = np.pad(img, pad, mode="edge")
    H, W = img.shape
    code = np.zeros((H, W), dtype=np.int64)
    shifted = lambda iy, ix: g[pad + iy:pad + iy + H, pad + ix:pad + ix + W]
    for p in range(P):
        # The neighbour offset is the same for every pixel, so each corner is one shifted slice.
        a = 2 * np.pi * p / P
        oy, ox = -R * np.sin(a), R * np.cos(a)
        oy, ox = round(oy, 9), round(ox, 9)          # exact grid points for axis-aligned neighbours
        iy, ix = int(np.floor(oy)), int(np.floor(ox))
        fy, fx = oy - iy, ox - ix
        v = shifted(iy, ix) * ((1 - fy) * (1 - fx))
        if fx:
            v = v + shifted(iy, ix + 1) * ((1 - fy) * fx)
        if fy:
            v = v + shifted(iy + 1, ix) * (fy * (1 - fx))
        if fx and fy:
            v = v + shifted(iy + 1, ix + 1) * (fy * fx)
        code |= (v >= img).astype(np.int64) << p
    lut, n_bins = _lbp_lut(P, mode)
    return lut[code], n_bins


def lbp_features(u: np.ndarray, stripes: int = 4) -> np.ndarray:
    feats = []
    maps = [lbp_codes(u, 8, 1.0, "uniform"), lbp_codes(u, 16, 2.0, "riu2")]
    edges = np.linspace(0, u.shape[0], stripes + 1).astype(int)
    for s in range(stripes):
        for codes, n_bins in maps:
            h = np.bincount(codes[edges[s]:edges[s + 1]].ravel(), minlength=n_bins).astype(np.float64)
            feats.append(h / h.sum())
    return np.concatenate(feats)


# ------------------------------------------------------------------------------------------ GLCM
GLCM_LEVELS = 32
GLCM_DISTANCES = (1, 2, 4)
GLCM_DIRS = {"time": (0, 1), "freq": (1, 0), "diag": (1, 1), "anti": (1, -1)}
GLCM_PROPS = ("contrast", "dissimilarity", "homogeneity", "energy", "correlation", "entropy")


def glcm_features(u: np.ndarray, levels: int = GLCM_LEVELS) -> np.ndarray:
    q = np.minimum((u * levels).astype(np.int64), levels - 1)
    H, W = q.shape
    i, j = np.mgrid[0:levels, 0:levels]
    out = []
    for d in GLCM_DISTANCES:
        for dy, dx in GLCM_DIRS.values():
            dy, dx = dy * d, dx * d
            r0, r1 = max(0, -dy), H - max(0, dy)        # pixel (r, c) is paired with (r + dy, c + dx)
            c0, c1 = max(0, -dx), W - max(0, dx)
            a = q[r0:r1, c0:c1]
            b = q[r0 + dy:r1 + dy, c0 + dx:c1 + dx]
            M = np.bincount((a * levels + b).ravel(), minlength=levels * levels).reshape(levels, levels)
            M = (M + M.T).astype(np.float64)
            Pm = M / M.sum()
            mi, mj = (i * Pm).sum(), (j * Pm).sum()
            si, sj = np.sqrt(((i - mi) ** 2 * Pm).sum()), np.sqrt(((j - mj) ** 2 * Pm).sum())
            nz = Pm[Pm > 0]
            out += [
                ((i - j) ** 2 * Pm).sum(),
                (np.abs(i - j) * Pm).sum(),
                (Pm / (1.0 + (i - j) ** 2)).sum(),
                np.sqrt((Pm ** 2).sum()),
                ((i - mi) * (j - mj) * Pm).sum() / (si * sj) if si * sj > 1e-12 else 1.0,
                -(nz * np.log2(nz)).sum(),
            ]
    return np.asarray(out)


def glcm_feature_names() -> list[str]:
    return [f"glcm_{p}_{name}_d{d}" for d in GLCM_DISTANCES for name in GLCM_DIRS for p in GLCM_PROPS]


# ------------------------------------------------------------------------------------------- CNN
class CNNExtractor:
    """Frozen ImageNet ResNet18; returns the 512-d global-average-pooled embedding."""

    def __init__(self, batch: int = 64):
        import torch
        from torchvision.models import ResNet18_Weights, resnet18

        self.torch = torch
        m = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        m.fc = torch.nn.Identity()
        self.model = m.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.n_params = sum(p.numel() for p in self.model.parameters())
        self.batch = batch
        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

    def __call__(self, units: list[np.ndarray]) -> np.ndarray:
        torch = self.torch
        out = []
        with torch.no_grad():
            for s in range(0, len(units), self.batch):
                x = torch.from_numpy(np.stack(units[s:s + self.batch])[:, None].astype(np.float32))
                x = torch.flip(x, dims=[2])               # low frequencies at the bottom, as displayed
                x = torch.nn.functional.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)
                x = (x.repeat(1, 3, 1, 1) - self.mean) / self.std
                out.append(self.model(x).numpy())
        return np.concatenate(out)


# ------------------------------------------------------------------------------------- pipeline
def extract_all(harmonized: list[np.ndarray], harm: Harmonizer, which=("lbp", "glcm", "cnn"),
                cnn: CNNExtractor | None = None) -> tuple[dict, dict]:
    """Return ({feature_set: array (n, d)}, {feature_set: seconds per image})."""
    units = [harm.to_unit(y) for y in harmonized]
    feats, secs = {}, {}
    if "lbp" in which:
        t = time.perf_counter()
        feats["lbp"] = np.stack([lbp_features(u) for u in units])
        secs["lbp"] = (time.perf_counter() - t) / len(units)
    if "glcm" in which:
        t = time.perf_counter()
        feats["glcm"] = np.stack([glcm_features(u) for u in units])
        secs["glcm"] = (time.perf_counter() - t) / len(units)
    if "cnn" in which:
        cnn = cnn or CNNExtractor()
        t = time.perf_counter()
        feats["cnn"] = cnn(units)
        secs["cnn"] = (time.perf_counter() - t) / len(units)
    return feats, secs


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("store", type=Path)
    ap.add_argument("--methods", nargs="+", default=["none"], help=f"any of {METHODS} or 'all'")
    ap.add_argument("--fit-query", required=True, help="pandas query selecting the images harmonizers are fitted on")
    ap.add_argument("--which", nargs="+", default=["lbp", "glcm", "cnn"])
    ap.add_argument("--device-col", default="filter_mode", help="device label column (spectrum_correction only)")
    ap.add_argument("--sc-fit-query", default="index == index",
                    help="images spectrum_correction is fitted on. It needs every target device, so the default "
                         "is all images (device labels only, no diagnosis labels)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    methods = METHODS if args.methods == ["all"] else args.methods

    idx, images = load_store(args.store)
    fit_mask = idx.eval(args.fit_query).to_numpy()
    devices = idx[args.device_col].to_numpy() if args.device_col in idx else None
    args.out.mkdir(parents=True, exist_ok=True)
    cnn = CNNExtractor() if "cnn" in args.which else None
    timing = {}
    sc_mask = idx.eval(args.sc_fit_query).to_numpy()
    fit_queries = {}
    for m in methods:
        h = Harmonizer(m)
        mask = sc_mask if h.needs_device else fit_mask
        fit_queries[m] = args.sc_fit_query if h.needs_device else args.fit_query
        t = time.perf_counter()
        h.fit([x for x, k in zip(images, mask) if k], devices[mask] if devices is not None else None)
        fit_s = time.perf_counter() - t
        t = time.perf_counter()
        hz = h.transform_many(images, devices if h.needs_device else None)
        harm_s = (time.perf_counter() - t) / len(images)
        feats, secs = extract_all(hz, h, args.which, cnn)
        np.savez_compressed(args.out / f"{m}.npz", segment_id=idx["segment_id"].to_numpy(), **feats)
        timing[m] = {"fit_s": fit_s, "harmonize_s_per_image": harm_s, **{f"{k}_s_per_image": v for k, v in secs.items()}}
        print(f"{m:20s} " + "  ".join(f"{k}:{v.shape[1]}" for k, v in feats.items())
              + f"  | harmonize {1000 * harm_s:.2f} ms/img, " + ", ".join(f"{k} {1000 * v:.1f} ms/img" for k, v in secs.items()))
    meta_path = args.out / "meta.json"
    if meta_path.exists():                       # keep timings of methods extracted in earlier runs
        old = json.loads(meta_path.read_text())
        timing = {**old.get("timing", {}), **timing}
        fit_queries = {**old.get("fit_query_per_method", {}), **fit_queries}
    meta = {"store": str(args.store), "fit_query_per_method": fit_queries, "n_fit_images": int(fit_mask.sum()),
            "n_images": len(images), "timing": timing,
            "cnn_params_frozen": cnn.n_params if cnn else None, "glcm_names": glcm_feature_names()}
    meta_path.write_text(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
