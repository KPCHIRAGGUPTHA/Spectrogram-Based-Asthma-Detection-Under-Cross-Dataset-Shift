"""Training-free spectrogram image harmonization methods.

Every method maps a log-power spectrogram image X (n_freq x n_frames, in dB) to a harmonized image.
"Training-free" means no gradient training and no labels: methods that need a reference only compute
summary statistics (percentiles, means) from the *training* images. Always call fit() on the training
split only; fitting on test images would leak target-domain information.

Methods (name -> what it does; output scale)
  none                 identity                                                    dB
  zscore               per-image (X - mean) / std                                  ~N(0,1)
  minmax               per-image (X - min) / (max - min)                           [0, 1]
  landmark             Nyul-Udupa / Bagci-Udupa histogram standardization: map the image's
                       intensity percentiles piecewise-linearly onto a standard scale learned
                       from the training images (paper 23)                         [0, 100]
  band_mean            remove each frequency band's time-average and add the training
                       reference profile; cancels any time-invariant channel response H(f),
                       since in dB a filter is additive: X_dB = S_dB + |H(f)|^2_dB  dB
  band_landmark        landmark standardization applied separately to every frequency band
                       (rows), each with its own standard scale (proposed)          [0, 100]
  spectrum_correction  device-aware baseline from paper 08: per-device mean magnitude spectrum
                       is scaled to the mean over devices. NEEDS device labels at fit and
                       transform time, so it is not label-free.                     dB

A useful consequence for the texture features: none/zscore/minmax/landmark are monotonic maps of the
whole image, so LBP codes (which only compare neighbours) are unchanged by them. Only the band-wise
methods and spectrum_correction can change LBP.
"""

from __future__ import annotations

import numpy as np

# Fixed (data-independent) display/quantisation range of each method's output, used by the texture and
# CNN feature extractors so that no per-image rescaling sneaks in after harmonization.
OUTPUT_RANGE = {
    "none": (-140.0, -20.0),
    "zscore": (-3.0, 3.0),
    "minmax": (0.0, 1.0),
    "landmark": (0.0, 100.0),
    "band_mean": (-140.0, -20.0),
    "band_landmark": (0.0, 100.0),
    "spectrum_correction": (-140.0, -20.0),
}
METHODS = list(OUTPUT_RANGE)

GLOBAL_LANDMARKS = (1, 10, 20, 30, 40, 50, 60, 70, 80, 90, 99)
# Band-wise: standardise the background distribution up to the 90th percentile; louder events above it
# (wheezes, crackles) are mapped by linear extrapolation, so their contrast to the background survives.
BAND_LANDMARKS = (2, 10, 25, 50, 75, 90)
S1, S2 = 0.0, 100.0


def _map_landmarks(x: np.ndarray, src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Piecewise-linear map src[i] -> dst[i], extended linearly beyond both ends (Nyul & Udupa 1999)."""
    src = np.maximum.accumulate(src + np.arange(len(src)) * 1e-9)  # strictly increasing
    y = np.interp(x, src, dst)
    lo, hi = x < src[0], x > src[-1]
    if lo.any():
        y[lo] = dst[0] + (x[lo] - src[0]) * (dst[1] - dst[0]) / (src[1] - src[0])
    if hi.any():
        y[hi] = dst[-1] + (x[hi] - src[-1]) * (dst[-1] - dst[-2]) / (src[-1] - src[-2])
    return y


def _to_unit_scale(lm: np.ndarray) -> np.ndarray:
    """Linearly map an image's landmarks so that the first -> S1 and the last -> S2."""
    span = max(lm[-1] - lm[0], 1e-9)
    return S1 + (lm - lm[0]) * (S2 - S1) / span


class Harmonizer:
    def __init__(self, method: str):
        if method not in OUTPUT_RANGE:
            raise ValueError(f"unknown method {method!r}; choose from {METHODS}")
        self.method = method
        self.range = OUTPUT_RANGE[method]
        self.state: dict = {}

    @property
    def needs_device(self) -> bool:
        return self.method == "spectrum_correction"

    # ---------------------------------------------------------------- fit
    def fit(self, images, devices=None) -> "Harmonizer":
        m = self.method
        if m in ("none", "zscore", "minmax"):
            return self
        if m == "landmark":
            p = np.array(GLOBAL_LANDMARKS)
            self.state["std"] = np.mean([_to_unit_scale(np.percentile(x, p)) for x in images], axis=0)
        elif m == "band_landmark":
            p = np.array(BAND_LANDMARKS)
            # per band: mean over images of the unit-scaled landmark vector -> (n_freq, n_landmarks)
            self.state["std"] = np.mean(
                [np.apply_along_axis(_to_unit_scale, 1, np.percentile(x, p, axis=1).T) for x in images], axis=0)
        elif m == "band_mean":
            self.state["ref"] = np.mean([x.mean(axis=1) for x in images], axis=0)
        elif m == "spectrum_correction":
            if devices is None:
                raise ValueError("spectrum_correction needs device labels")
            devices = np.asarray(devices)
            mags = {}
            for d in np.unique(devices):
                sel = [x for x, k in zip(images, devices) if k == d]
                mags[d] = np.mean([(10 ** (x / 20.0)).mean(axis=1) for x in sel], axis=0)  # s_bar_k
            ref = np.mean(list(mags.values()), axis=0)                                     # s_ref
            self.state["gain_db"] = {d: 20 * np.log10(ref / s) for d, s in mags.items()}   # 20 log10 c_k
        return self

    # ---------------------------------------------------------- transform
    def transform(self, x: np.ndarray, device=None) -> np.ndarray:
        m = self.method
        x = np.asarray(x, dtype=np.float64)
        if m == "none":
            y = x
        elif m == "zscore":
            y = (x - x.mean()) / max(x.std(), 1e-9)
        elif m == "minmax":
            y = (x - x.min()) / max(x.max() - x.min(), 1e-9)
        elif m == "landmark":
            src = np.percentile(x, GLOBAL_LANDMARKS)
            y = _map_landmarks(x.ravel(), src, self.state["std"]).reshape(x.shape)
        elif m == "band_landmark":
            src = np.percentile(x, BAND_LANDMARKS, axis=1).T          # (n_freq, n_landmarks)
            y = np.vstack([_map_landmarks(x[f], src[f], self.state["std"][f]) for f in range(x.shape[0])])
        elif m == "band_mean":
            y = x - x.mean(axis=1, keepdims=True) + self.state["ref"][:, None]
        elif m == "spectrum_correction":
            if device is None:
                raise ValueError("spectrum_correction needs the device label of each image")
            if device not in self.state["gain_db"]:
                raise ValueError(f"spectrum_correction was not fitted on device {device!r}: it needs "
                                 "recordings from every target device at fit time")
            y = x + self.state["gain_db"][device][:, None]
        return y.astype(np.float32)

    def transform_many(self, images, devices=None) -> list[np.ndarray]:
        if devices is None:
            devices = [None] * len(images)
        return [self.transform(x, d) for x, d in zip(images, devices)]

    def to_unit(self, y: np.ndarray) -> np.ndarray:
        """Clip to the method's fixed output range and scale to [0, 1] (same for every image)."""
        lo, hi = self.range
        return np.clip((y - lo) / (hi - lo), 0.0, 1.0)
