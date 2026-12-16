"""Tables and figure for Experiment 3 (KAUH <-> SPRSound) from results/exp3/*.  python code/exp3_report.py

Same statistics as exp2_report: recording-level metrics; cross = mean of KtoS and StoK balanced accuracy;
95% CI from a patient-cluster bootstrap stratified by dataset x class (2000x), paired between methods.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp1_report import FEAT_ORDER, METHOD_ORDER, md, metrics  # noqa: E402
from exp2_report import LABEL, Boot, fmt  # noqa: E402

PROJECT = Path(__file__).resolve().parents[1]
CROSS = ("KtoS", "StoK")


def main(res: Path) -> int:
    pred = pd.read_csv(res / "predictions.csv")
    out = ["# Experiment 3: cross-dataset shift KAUH <-> SPRSound (asthma vs normal)\n"]
    out += ["## Data\n", md(pd.read_csv(res / "data_summary.csv"), index=False), ""]

    rows = []
    for (s, m, f, r), d in pred.groupby(["scenario", "method", "features", "repeat"]):
        rows.append({"scenario": s, "method": m, "features": f, "repeat": r,
                     **metrics(d["y"].to_numpy(), d["prob"].to_numpy())})
    mcols = ["acc", "precision", "recall", "specificity", "f1", "bacc", "auc"]
    agg = pd.DataFrame(rows).groupby(["scenario", "method", "features"])[mcols].mean()
    agg.to_csv(res / "metrics.csv")

    st = pred.drop_duplicates("patient_id").set_index("patient_id")
    assert pred.groupby("patient_id")["y"].nunique().max() == 1
    boot = Boot(st["domain"] + "_" + st["y"].astype(str))
    grp = {k: d for k, d in pred.groupby(["scenario", "method", "features"])}
    ci = {k: boot.ci(d) for k, d in grp.items()}
    for k, (pt, _, _) in ci.items():
        assert abs(pt - agg.loc[k, "bacc"]) < 1e-9, k
    cross = {}
    for m in METHOD_ORDER:
        for f in FEAT_ORDER:
            if all((s, m, f) in grp for s in CROSS):
                cross[(m, f)] = pd.concat([grp[(s, m, f)] for s in CROSS])
                ci[("cross", m, f)] = boot.ci(cross[(m, f)])

    def table(f):
        t = []
        for m in METHOD_ORDER:
            if ("KtoS", m, f) not in grp:
                continue
            t.append({"Method": LABEL[m], "KAUH->SPR": fmt(*ci[("KtoS", m, f)]), "SPR->KAUH": fmt(*ci[("StoK", m, f)]),
                      "Cross mean": fmt(*ci[("cross", m, f)]),
                      "Within KAUH": f"{100 * agg.loc[('K_within', m, f), 'bacc']:.1f}",
                      "Within SPR": f"{100 * agg.loc[('S_within', m, f), 'bacc']:.1f}"})
        return pd.DataFrame(t)

    main_tab = table("late")
    main_tab.to_csv(res / "table_exp3_bacc_late.csv", index=False)
    out += ["## Balanced accuracy (%), late fusion, 95% cluster-bootstrap CI\n", md(main_tab, index=False), ""]
    for f in FEAT_ORDER:
        if f != "late":
            out += [f"### Features: {f}\n", md(table(f), index=False), ""]

    t2 = agg.loc[list(CROSS)].reset_index()
    t2 = t2[t2["features"] == "late"].copy()
    t2["method"] = pd.Categorical(t2["method"], METHOD_ORDER)
    t2 = t2.sort_values(["scenario", "method"])
    t2[mcols] = (100 * t2[mcols]).round(1)
    t2.to_csv(res / "table2_cross_dataset_late.csv", index=False)
    out += ["## All metrics (%), late fusion\n", md(t2[["scenario", "method"] + mcols], index=False), ""]

    deltas = []
    for f in FEAT_ORDER:
        for m in METHOD_ORDER:
            for ref in ("none", "spectrum_correction", "band_mean"):
                if m == ref or (m, f) not in cross or (ref, f) not in cross:
                    continue
                for s in CROSS + ("cross",):
                    a = cross[(m, f)] if s == "cross" else grp[(s, m, f)]
                    b = cross[(ref, f)] if s == "cross" else grp[(s, ref, f)]
                    pt, lo, hi = boot.ci(a, b)
                    deltas.append({"method": m, "features": f, "vs": ref, "scenario": s,
                                   "delta_bacc": round(100 * pt, 1), "ci_lo": round(100 * lo, 1),
                                   "ci_hi": round(100 * hi, 1)})
    dl = pd.DataFrame(deltas)
    dl.to_csv(res / "deltas.csv", index=False)
    show = dl[dl["method"].isin(["band_landmark", "band_mean"]) & dl["features"].isin(["late", "cnn", "lbp", "glcm"])]
    out += ["## Band-wise methods: paired difference in balanced accuracy (points)\n", md(show, index=False), ""]

    pr = pd.read_csv(res / "dataset_probe.csv")
    pt = (100 * pr.pivot(index="method", columns="features", values="dataset_probe_bacc").reindex(METHOD_ORDER)).round(1)
    pt.to_csv(res / "dataset_probe_table.csv")
    out += ["## Dataset probe: balanced accuracy (%) predicting KAUH vs SPR from the features\n", md(pt), ""]

    (res / "report.md").write_text("\n".join(out), encoding="utf-8")
    figure(res, ci, pt)
    print("\n".join(out))
    return 0


def figure(res: Path, ci: dict, probe: pd.DataFrame) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ms = [m for m in METHOD_ORDER if ("KtoS", m, "late") in ci]
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={"width_ratios": [2.2, 1]})
    x = np.arange(len(ms))
    for k, (s, lab, col) in enumerate((("KtoS", "KAUH → SPRSound", "#4C72B0"), ("StoK", "SPRSound → KAUH", "#DD8452"))):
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
        fig.savefig(res / f"fig_exp3.{ext}", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]) if len(sys.argv) > 1 else PROJECT / "results/exp3"))
