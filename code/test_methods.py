"""Self-checks for harmonize.py and features.py. Run: python code/test_methods.py"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import glcm_features, lbp_codes, lbp_features  # noqa: E402
from harmonize import METHODS, Harmonizer  # noqa: E402

rng = np.random.default_rng(0)
F, T = 64, 309
base = [rng.normal(-90, 8, (F, T)) + np.linspace(10, -20, F)[:, None] for _ in range(20)]
h_dev = np.linspace(-15, 5, F)  # a "device" frequency response, in dB


def test_band_mean_cancels_channel():
    h = Harmonizer("band_mean").fit(base)
    x = base[0]
    assert np.allclose(h.transform(x), h.transform(x + h_dev[:, None]), atol=1e-4)


def test_band_landmark_cancels_channel_and_gain():
    h = Harmonizer("band_landmark").fit(base)
    x = base[1]
    y1, y2 = h.transform(x), h.transform(1.3 * x + h_dev[:, None] - 7)   # affine per band
    assert np.allclose(y1, y2, atol=1e-3)


def test_landmark_maps_to_standard_scale():
    h = Harmonizer("landmark").fit(base)
    y = h.transform(base[2] * 0.5 - 30)
    p = np.percentile(y, [1, 99])
    assert abs(p[0] - h.state["std"][0]) < 0.5 and abs(p[1] - h.state["std"][-1]) < 0.5


def test_spectrum_correction_equalises_devices():
    imgs = base[:10] + [x + h_dev[:, None] for x in base[10:]]
    dev = ["a"] * 10 + ["b"] * 10
    h = Harmonizer("spectrum_correction").fit(imgs, dev)
    ma = np.mean([h.transform(x, "a").mean(axis=1) for x in imgs[:10]], axis=0)
    mb = np.mean([h.transform(x, "b").mean(axis=1) for x in imgs[10:]], axis=0)
    assert np.abs(ma - mb).max() < 1.0


def test_all_methods_run_and_shape():
    for m in METHODS:
        h = Harmonizer(m).fit(base, ["a"] * len(base))
        y = h.transform(base[0], "a")
        assert y.shape == (F, T) and np.isfinite(y).all(), m
        u = h.to_unit(y)
        assert u.min() >= 0 and u.max() <= 1


def test_lbp_known_pattern_and_invariance():
    img = np.zeros((5, 5)); img[2, 2] = 1.0                     # isolated peak: all neighbours < centre
    codes, _ = lbp_codes(img, 8, 1.0, "riu2")
    assert codes[2, 2] == 0                                     # zero 1-bits
    flat = np.ones((5, 5))
    assert (lbp_codes(flat, 8, 1.0, "riu2")[0] == 8).all()      # all neighbours >= centre
    u = rng.random((64, 100))
    f1, f2 = lbp_features(u), lbp_features(u ** 2)              # monotonic map
    assert np.abs(f1 - f2).max() < 0.05                          # only interpolated points may differ
    assert np.allclose(f1.reshape(4, -1)[:, :59].sum(axis=1), 1)


def test_glcm_known_values():
    u = np.tile([0.0, 0.99], (8, 8))                             # columns alternate 0 / 31
    f = glcm_features(u).reshape(3, 4, 6)                        # (distance, direction, prop)
    # d=1 along time: every pair differs by 31 levels -> contrast 31^2, homogeneity 1/(1+31^2)
    assert np.isclose(f[0, 0, 0], 31 ** 2) and np.isclose(f[0, 0, 2], 1 / (1 + 31 ** 2))
    # d=1 along frequency: rows identical -> contrast 0, correlation 1
    assert np.isclose(f[0, 1, 0], 0) and np.isclose(f[0, 1, 4], 1)
    # d=2 along time: same column parity -> contrast 0
    assert np.isclose(f[1, 0, 0], 0)


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print("ok ", t.__name__)
    print(f"{len(tests)} tests passed")
