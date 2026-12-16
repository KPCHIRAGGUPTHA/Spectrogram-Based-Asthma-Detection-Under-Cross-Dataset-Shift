"""Tables and figure for Experiment 2 from results/exp2/*.  python code/exp2_report.py [results/exp2]

Recording-level metrics (KAUH: mean segment probability per recording; V2: one segment per clip).
  KtoV, VtoK, KtoV_naive: one train/test run, metric on the test set.
  K_within, V_within: metric on the pooled out-of-fold predictions of a repeat, averaged over repeats.
  cross = mean of KtoV and VtoK balanced accuracy.
  95% CI: cluster bootstrap (2000x; KAUH patient / V2 group) of exactly that statistic; differences
  between methods are paired (same resamples).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp1_report as e1  # noqa: E402
from exp1_report import FEAT_ORDER, METHOD_ORDER, md, metrics  # noqa: E402

PROJECT = Path(__file__).resolve().parents[1]
SCEN = ["KtoV", "VtoK", "KtoV_naive", "K_within", "V_within"]
LABEL = {"none": "None (raw dB)", "zscore": "Z-score", "minmax": "Min-max", "landmark": "Global landmark",
         "band_mean": "Band mean", "spectrum_correction": "Spectrum correction*", "band_landmark": "Band landmark (proposed)"}


class Boot(e1.Bootstrap):
    """Cluster bootstrap stratified by (dataset, class): each resample keeps the number of clusters of every
    stratum (V2 clean has only 6 asthma groups, so unstratified resamples can contain none)."""

    def __init__(self, strata: pd.Series, n_boot: int = e1.N_BOOT, seed: int = 0):
        clusters = sorted(strata.index)
        self.pid = {p: i for i, p in enumerate(clusters)}
        rng = np.random.default_rng(seed)
        self.W = np.zeros((n_boot, len(clusters)))
        for _, members in strata.groupby(strata):
            cols = np.array([self.pid[c] for c in members.index])
            draws = rng.integers(0, len(cols), (n_boot, len(cols)))
            np.add.at(self.W, (np.repeat(np.arange(n_boot), len(cols)), cols[draws].ravel()), 1)

    def _stat(self, d, W):
        old = e1.GROUP
        e1.GROUP = ["scenario", "repeat"]
        try:
            return super()._stat(d, W)
        finally:
            e1.GROUP = old


def fmt(pt, lo, hi):
    return f"{100 * pt:.1f} [{100 * lo:.1f}, {100 * hi:.1f}]"


def main(res: Path) -> int:
    pred = pd.read_csv(res / "predictions.csv")
    out = ["# Experiment 2: cross-dataset shift KAUH <-> Asthma Detection V2 (asthma vs normal)\n"]
    summ = pd.read_csv(res / "data_summary.csv")
    out += ["## Data\n", md(summ, index=False), ""]

    # ---- metrics per scenario/method/features (repeat-averaged)
    rows = []
    for (s, m, f, r), d in pred.groupby(["scenario", "method", "features", "repeat"]):
        rows.append({"scenario": s, "method": m, "features": f, "repeat": r, **metrics(d["y"].to_numpy(), d["prob"].to_numpy())})
    per = pd.DataFrame(rows)
    mcols = ["acc", "precision", "recall", "specificity", "f1", "bacc", "auc"]
    agg = per.groupby(["scenario", "method", "features"])[mcols].mean()
    agg.to_csv(res / "metrics.csv")

    # V2 group P53 holds both clean clips and KAUH copies: the copied part becomes its own cluster.
    pred["patient_id"] = np.where(pred["kauh_copy"], pred["patient_id"] + "_kauhcopy", pred["patient_id"])
    st = pred.drop_duplicates("patient_id").set_index("patient_id")
    assert pred.groupby("patient_id")["y"].nunique().max() == 1
    boot = Boot(st["domain"] + "_" + st["y"].astype(str) + "_" + st["kauh_copy"].astype(str))
    grp = {k: d for k, d in pred.groupby(["scenario", "method", "features"])}
    ci = {k: boot.ci(d) for k, d in grp.items()}
    for k, (pt, _, _) in ci.items():
        assert abs(pt - agg.loc[k, "bacc"]) < 1e-9, k
    cross = {}
    for m in METHOD_ORDER:
        for f in FEAT_ORDER:
            parts = [grp.get((s, m, f)) for s in ("KtoV", "VtoK")]
            if all(p is not None for p in parts):
                cross[(m, f)] = pd.concat(parts)
                ci[("cross", m, f)] = boot.ci(cross[(m, f)])

    # ---- main table: balanced accuracy, late fusion and every feature set
    def table(f):
        t = []
        for m in METHOD_ORDER:
            if ("KtoV", m, f) not in grp:
                continue
            t.append({"Method": LABEL[m],
                      "KAUH->V2": fmt(*ci[("KtoV", m, f)]), "V2->KAUH": fmt(*ci[("VtoK", m, f)]),
                      "Cross mean": fmt(*ci[("cross", m, f)]),
                      "Within KAUH": f"{100 * agg.loc[('K_within', m, f), 'bacc']:.1f}",
                      "Within V2": f"{100 * agg.loc[('V_within', m, f), 'bacc']:.1f}",
                      "KAUH->V2 naive (leaky)": f"{100 * agg.loc[('KtoV_naive', m, f), 'bacc']:.1f}"})
        return pd.DataFrame(t)

    main_tab = table("late")
    main_tab.to_csv(res / "table_exp2_bacc_late.csv", index=False)
    out += ["## Balanced accuracy (%), late fusion, 95% cluster-bootstrap CI\n", md(main_tab, index=False), ""]
    for f in FEAT_ORDER:
        if f != "late":
            out += [f"### Features: {f}\n", md(table(f), index=False), ""]

    # ---- template Table 2 metrics for the cross-dataset scenarios
    t2 = agg.loc[["KtoV", "VtoK"]].reset_index()
    t2 = t2[t2["features"] == "late"].copy()
    t2["method"] = pd.Categorical(t2["method"], METHOD_ORDER)
    t2 = t2.sort_values(["scenario", "method"])
    t2[mcols] = (100 * t2[mcols]).round(1)
    t2.to_csv(res / "table2_cross_dataset_late.csv", index=False)
    out += ["## All metrics (%), late fusion\n", md(t2[["scenario", "method"] + mcols], index=False), ""]

    # ---- paired deltas
    deltas = []
    for f in FEAT_ORDER:
        for m in METHOD_ORDER:
            for ref in ("none", "spectrum_correction", "band_mean"):
                if m == ref or (m, f) not in cross or (ref, f) not in cross:
                    continue
                for s in ("KtoV", "VtoK", "cross"):
                    a = cross[(m, f)] if s == "cross" else grp[(s, m, f)]
                    b = cross[(ref, f)] if s == "cross" else grp[(s, ref, f)]
                    pt, lo, hi = boot.ci(a, b)
                    deltas.append({"method": m, "features": f, "vs": ref, "scenario": s,
                                   "delta_bacc": round(100 * pt, 1), "ci_lo": round(100 * lo, 1), "ci_hi": round(100 * hi, 1)})
    dl = pd.DataFrame(deltas)
    dl.to_csv(res / "deltas.csv", index=False)
    show = dl[(dl["method"] == "band_landmark") & dl["features"].isin(["late", "cnn", "lbp", "glcm"])]
    out += ["## Band landmark: paired difference in balanced accuracy (points)\n", md(show, index=False), ""]

    # ---- dataset probe
    pr = pd.read_csv(res / "dataset_probe.csv")
    pt = pr.pivot(index="method", columns="features", values="dataset_probe_bacc").reindex(METHOD_ORDER)
    pt = (100 * pt).round(1)
    pt.to_csv(res / "dataset_probe_table.csv")
    out += ["## Dataset probe: balanced accuracy (%) predicting KAUH vs V2 clean from the features\n", md(pt), ""]

    (res / "report.md").write_text("\n".join(out), encoding="utf-8")
    figure(res, ci, pt)
    print("\n".join(out))
    return 0


def figure(res: Path, ci: dict, probe: pd.DataFrame) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ms = [m for m in METHOD_ORDER if ("KtoV", m, "late") in ci]
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={"width_ratios": [2.2, 1]})
    x = np.arange(len(ms))
    for k, (s, lab, col) in enumerate((("KtoV", "KAUH → V2", "#4C72B0"), ("VtoK", "V2 → KAUH", "#DD8452"))):
        pts = np.array([ci[(s, m, "late")] for m in ms]) * 100
        a.bar(x + (k - 0.5) * 0.38, pts[:, 0], 0.38, label=lab, color=col,
              edgecolor=["#C00000" if m == "band_landmark" else "none" for m in ms], linewidth=1.6)
        a.errorbar(x + (k - 0.5) * 0.38, pts[:, 0], yerr=[pts[:, 0] - pts[:, 1], pts[:, 2] - pts[:, 0]],
                   fmt="none", ecolor="k", capsize=2, lw=0.8)
    a.axhline(50, ls="--", c="grey", lw=0.8)
    a.annotate("chance", (1.005, 50), xycoords=("axes fraction", "data"), fontsize=7, color="grey", va="center")
    a.set_xticks(x, [LABEL[m].replace(" (proposed)", "\n(proposed)") for m in ms], rotation=30, ha="right", fontsize=7.5)
    a.set_ylabel("Balanced accuracy (%)")
    a.set_ylim(30, 100)
    a.set_title("(a) Cross-dataset, late fusion (95% CI)", fontsize=9)
    a.legend(fontsize=7.5, loc="upper left", frameon=False)
    p = probe.loc[ms, "early"]
    b.barh(np.arange(len(ms)), p.values, color=["#C00000" if m == "band_landmark" else "#8C8C8C" for m in ms])
    b.axvline(50, ls="--", c="grey", lw=0.8)
    b.set_yticks(np.arange(len(ms)), [LABEL[m].replace(" (proposed)", "") for m in ms], fontsize=7.5)
    b.invert_yaxis()
    b.set_xlim(40, 100)
    b.set_xlabel("Dataset-probe balanced acc. (%)")
    b.set_title("(b) Dataset identity in features\n(early fusion; lower = better)", fontsize=9)
    fig.text(0.01, 0.005, "* spectrum correction needs device labels and the unlabelled test set at fit time.",
             fontsize=6.5, color="dimgray")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(res / f"fig_exp2.{ext}", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]) if len(sys.argv) > 1 else PROJECT / "results/exp2"))
