"""Figures for the manuscript (written to paper/figures/, PNG 300 dpi + PDF).

  fig1_pipeline         proposed framework, block diagram
  fig2_harmonization    one asthma patient's recording in the three filter modes, before and after
                        band-landmark harmonization (fitted on Bell images of OTHER patients)
  fig4_directions       balanced accuracy per train/test filter-mode pair, none vs band-landmark (late fusion)
  (fig3 is results/exp1/fig_exp1_bacc from exp1_report.py, fig5 is results/exp2/fig_exp2 from
   exp2_report.py, fig6 is results/exp3/fig_exp3 from exp3_report.py; all copied here)

    python code/paper_figures.py
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from harmonize import Harmonizer  # noqa: E402
from store import load_store  # noqa: E402

PROJECT = Path(__file__).resolve().parents[1]
OUT = PROJECT / "paper" / "figures"
MODE_NAMES = {"bell": "Bell (20–200 Hz)", "diaphragm": "Diaphragm (100–500 Hz)", "extended": "Extended (50–500 Hz)"}


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig1_pipeline():
    fig, ax = plt.subplots(figsize=(11, 3.4))
    ax.set_xlim(0, 106), ax.set_ylim(0, 34), ax.axis("off")

    def box(x, y, w, h, text, fc="#dce6f1", ec="#1f4e79", bold=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=fc, ec=ec, lw=1.1))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=7.2,
                fontweight="bold" if bold else "normal", linespacing=1.25)

    def arrow(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=10, lw=1, color="#333"))

    box(1, 13, 11, 9, "Lung-sound\nrecording\n(4 kHz)")
    box(15.5, 13, 13, 9, "Log-mel\nspectrogram\n64 × 309, dB\n(5 s segments)")
    box(31.5, 11, 17, 13, "Band-wise landmark\nharmonization\n(training-free;\nreference = training\nimages only)",
        fc="#f4d7d6", ec="#c0504d", bold=True)
    box(51, 24, 14, 7, "LBP histograms\n(308-d)")
    box(51, 13.5, 14, 7, "GLCM statistics\n(72-d)")
    box(51, 3, 14, 7, "Frozen ResNet18\n(512-d)")
    for y in (27.5, 17, 6.5):
        box(68.5, y - 3, 11, 6, "Logistic\nregression")
        arrow(65.6, y, 68.3, y)
    box(83, 13, 11, 9, "Mean of\nprobabilities\n(late fusion)")
    box(97, 13, 8, 9, "Asthma\nor normal")
    arrow(12.2, 17.5, 15.3, 17.5)
    arrow(28.8, 17.5, 31.3, 17.5)
    for y in (27.5, 17, 6.5):
        arrow(49.0, 17.5, 50.8, y)
        arrow(79.7, y, 82.8, 17.5)
    arrow(94.2, 17.5, 96.8, 17.5)
    ax.text(57.5, 33, "Texture + deep features", ha="center", fontsize=7.5, style="italic")
    ax.text(39.5, 8.3, "fit: percentile landmarks per\nfrequency band of training images", ha="center",
            va="top", fontsize=6.5, color="#7a2f2d")
    save(fig, "fig1_pipeline")


def fig2_harmonization(patient="KAUH_P001"):
    store = PROJECT / "features/kauh_logmel"
    idx, imgs = load_store(store, "y_asthma_vs_normal == y_asthma_vs_normal")
    ref = [x for x, (_, r) in zip(imgs, idx.iterrows()) if r["filter_mode"] == "bell" and r["patient_id"] != patient]
    h = Harmonizer("band_landmark").fit(ref)
    sel = idx[(idx["patient_id"] == patient) & (idx["seg_idx"] == 0)]
    diag = sel["diagnosis"].iloc[0]
    fig, axes = plt.subplots(2, 3, figsize=(10, 4.6), sharex=True, sharey=True)
    raw_rng, h_rng = (-130, -30), (-20, 120)
    for j, mode in enumerate(("bell", "diaphragm", "extended")):
        r = sel[sel["filter_mode"] == mode].index[0]
        x = imgs[r]
        t = np.arange(x.shape[1]) * 0.016
        for i, (img, rng, cmap) in enumerate(((x, raw_rng, "magma"), (h.transform(x), h_rng, "magma"))):
            im = axes[i, j].imshow(img, origin="lower", aspect="auto", cmap=cmap, vmin=rng[0], vmax=rng[1],
                                   extent=(0, t[-1], 0, 64))
            if j == 2:
                cb = fig.colorbar(im, ax=axes[i, :].tolist(), fraction=0.025, pad=0.01)
                cb.set_label("dB" if i == 0 else "standard scale", fontsize=8)
                cb.ax.tick_params(labelsize=7)
        axes[0, j].set_title(MODE_NAMES[mode], fontsize=9)
    for i, lab in enumerate(("(a) Raw log-mel", "(b) Band-landmark")):
        axes[i, 0].set_ylabel(f"{lab}\nmel band", fontsize=8)
    for ax in axes[1]:
        ax.set_xlabel("time (s)", fontsize=8)
    for ax in axes.ravel():
        ax.tick_params(labelsize=7)
    fig.suptitle(f"Same {diag} recording ({patient.replace('KAUH_', '')}) released in three filter modes",
                 fontsize=9.5, y=1.0)
    save(fig, "fig2_harmonization")


def fig4_directions():
    mat = pd.read_csv(PROJECT / "results/exp1/direction_matrix_late.csv")
    modes = ["bell", "diaphragm", "extended"]
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.2), sharey=True)
    for ax, (m, title) in zip(axes, (("none", "(a) No harmonization"), ("band_landmark", "(b) Band-landmark"))):
        M = mat[mat["method"] == m].set_index("train_mode").loc[modes, modes].to_numpy()
        im = ax.imshow(M, cmap="RdYlGn", vmin=50, vmax=90)
        for a in range(3):
            for b in range(3):
                ax.text(b, a, f"{M[a, b]:.1f}", ha="center", va="center", fontsize=9,
                        fontweight="bold" if a == b else "normal")
        ax.set_xticks(range(3), [s.capitalize() for s in modes], fontsize=8)
        ax.set_yticks(range(3), [s.capitalize() for s in modes], fontsize=8)
        ax.set_xlabel("test mode", fontsize=8)
        ax.set_title(title, fontsize=9.5)
    axes[0].set_ylabel("training mode", fontsize=8)
    cb = fig.colorbar(im, ax=axes.tolist(), fraction=0.03, pad=0.02)
    cb.set_label("balanced accuracy (%)", fontsize=8)
    cb.ax.tick_params(labelsize=7)
    save(fig, "fig4_directions")


def main() -> int:
    fig1_pipeline()
    fig2_harmonization()
    fig4_directions()
    for ext in ("png", "pdf"):
        shutil.copy(PROJECT / f"results/exp1/fig_exp1_bacc.{ext}", OUT / f"fig3_exp1_bacc.{ext}")
        shutil.copy(PROJECT / f"results/exp2/fig_exp2.{ext}", OUT / f"fig5_exp2.{ext}")
        shutil.copy(PROJECT / f"results/exp3/fig_exp3.{ext}", OUT / f"fig6_exp3.{ext}")
    print("figures ->", OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
