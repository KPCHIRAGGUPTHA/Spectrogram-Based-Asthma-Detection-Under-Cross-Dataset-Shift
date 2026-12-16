"""Tables and figure for Experiment 1 from results/exp1/*.  python code/exp1_report.py [results/exp1]

All metrics are recording-level (one decision per recording, mean segment probability >= 0.5).
  cross  = train mode != test mode (6 directions);  within = train mode == test mode (3).
  mean +- sd: per repeat, metric averaged over directions; then mean and sd over repeats.
  95% CI: patient-cluster bootstrap (2000x) of that same statistic (balanced accuracy per repeat and
          direction, averaged), so the CI belongs to the number printed in the table and the figure.
  Delta vs none / spectrum_correction / band_mean: paired bootstrap of the difference (same resamples).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

PROJECT = Path(__file__).resolve().parents[1]
N_BOOT = 2000
METHOD_ORDER = ["none", "zscore", "minmax", "landmark", "band_mean", "spectrum_correction", "band_landmark"]
FEAT_ORDER = ["lbp", "glcm", "cnn", "early", "late_tex", "late"]


def md(df: pd.DataFrame, index: bool = True) -> str:
    """Markdown table without the optional `tabulate` dependency."""
    d = df.reset_index() if index else df
    cols = [" / ".join(map(str, c)) if isinstance(c, tuple) else str(c) for c in d.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for row in d.itertuples(index=False):
        lines.append("| " + " | ".join("" if (isinstance(v, float) and np.isnan(v)) else str(v) for v in row) + " |")
    return "\n".join(lines)


def metrics(y: np.ndarray, p: np.ndarray) -> dict:
    yhat = (p >= 0.5).astype(int)
    tp, tn = int(((yhat == 1) & (y == 1)).sum()), int(((yhat == 0) & (y == 0)).sum())
    fp, fn = int(((yhat == 1) & (y == 0)).sum()), int(((yhat == 0) & (y == 1)).sum())
    rec = tp / max(tp + fn, 1)
    spec = tn / max(tn + fp, 1)
    prec = tp / max(tp + fp, 1)
    return {"acc": (tp + tn) / len(y), "precision": prec, "recall": rec, "specificity": spec,
            "f1": 2 * prec * rec / max(prec + rec, 1e-12), "bacc": (rec + spec) / 2,
            "auc": roc_auc_score(y, p) if len(set(y)) == 2 else np.nan}


GROUP = ["repeat", "train_mode", "test_mode"]


class Bootstrap:
    """Patient-cluster bootstrap of the SAME statistic as Table 2: balanced accuracy computed per
    (repeat, train mode, test mode), averaged over directions and repeats. One set of resampled patient
    multiplicities is shared by every method, so differences between methods are paired."""

    def __init__(self, patients, n_boot: int = N_BOOT, seed: int = 0):
        self.pid = {p: i for i, p in enumerate(sorted(patients))}
        n = len(self.pid)
        draws = np.random.default_rng(seed).integers(0, n, (n_boot, n))
        self.W = np.zeros((n_boot, n))
        np.add.at(self.W, (np.repeat(np.arange(n_boot), n), draws.ravel()), 1)

    def _stat(self, d: pd.DataFrame, W: np.ndarray) -> np.ndarray:
        vals = []
        for _, g in d.groupby(GROUP):
            w = W[:, g["patient_id"].map(self.pid).to_numpy()]
            y, yhat = g["y"].to_numpy() == 1, g["prob"].to_numpy() >= 0.5
            with np.errstate(invalid="ignore", divide="ignore"):
                sens = (w @ (yhat & y)) / (w @ y)
                spec = (w @ (~yhat & ~y)) / (w @ ~y)
            vals.append((sens + spec) / 2)
        return np.nanmean(np.vstack(vals), axis=0)

    def ci(self, d: pd.DataFrame, other: pd.DataFrame | None = None):
        """(point, lo, hi). With `other`: difference d - other, paired on the same resamples."""
        ones = np.ones((1, self.W.shape[1]))
        point, boot = self._stat(d, ones)[0], self._stat(d, self.W)
        if other is not None:
            point -= self._stat(other, ones)[0]
            boot = boot - self._stat(other, self.W)
        lo, hi = np.nanpercentile(boot, [2.5, 97.5])
        return point, lo, hi


def main(res: Path) -> int:
    pred = pd.read_csv(res / "predictions.csv")
    pred["cond"] = np.where(pred["train_mode"] == pred["test_mode"], "within", "cross")
    out_lines = ["# Experiment 1: KAUH filter-mode shift (asthma vs normal)\n"]
    cfg = json.loads((res / "config.json").read_text())
    out_lines.append(f"{cfg['n_patients']} patients ({cfg['n_asthma']} asthma), {cfg['repeats']}x{cfg['folds']}-fold "
                     f"patient-grouped CV; {cfg['classifier']}; recording-level decisions.\n")

    # ---- per repeat x direction metrics
    rows = []
    for key, d in pred.groupby(["method", "features", "train_mode", "test_mode", "repeat"]):
        rows.append(dict(zip(["method", "features", "train_mode", "test_mode", "repeat"], key),
                         cond="within" if key[2] == key[3] else "cross", **metrics(d["y"].to_numpy(), d["prob"].to_numpy())))
    per = pd.DataFrame(rows)
    per.to_csv(res / "metrics_per_direction.csv", index=False)
    mcols = ["acc", "precision", "recall", "specificity", "f1", "bacc", "auc"]

    rep_mean = per.groupby(["method", "features", "cond", "repeat"])[mcols].mean()
    agg = rep_mean.groupby(["method", "features", "cond"]).agg(["mean", "std"])

    # ---- bootstrap CIs of the Table 2 statistic (paired across methods)
    boot = Bootstrap(pred["patient_id"].unique())
    groups = {k: d for k, d in pred.groupby(["method", "features", "cond"])}
    ci = {k: boot.ci(d) for k, d in groups.items()}
    for k, (pt, _, _) in ci.items():          # the bootstrap point estimate must equal the table mean
        assert abs(pt - agg.loc[k, ("bacc", "mean")]) < 1e-9, k
    deltas = []
    for (m, f, c), d in groups.items():
        if c != "cross":
            continue
        for ref in ("none", "spectrum_correction", "band_mean"):
            if m == ref or (ref, f, c) not in groups:
                continue
            pt, lo, hi = boot.ci(d, groups[(ref, f, c)])
            deltas.append({"method": m, "features": f, "vs": ref, "delta_bacc": pt, "ci_lo": lo, "ci_hi": hi})
    deltas = pd.DataFrame(deltas)
    deltas.to_csv(res / "deltas_cross.csv", index=False)

    # ---- Table 2: cross-mode performance (template format + bacc, auc)
    def fmt(m, f, c, col):
        mu, sd = agg.loc[(m, f, c), (col, "mean")], agg.loc[(m, f, c), (col, "std")]
        return f"{100 * mu:.1f} ± {100 * sd:.1f}"

    methods = [m for m in METHOD_ORDER if m in pred["method"].unique()]
    feats = [f for f in FEAT_ORDER if f in pred["features"].unique()]
    t2 = []
    for m in methods:
        for f in feats:
            if (m, f, "cross") not in agg.index:
                continue
            pt, lo, hi = ci[(m, f, "cross")]
            w = agg.loc[(m, f, "within"), ("bacc", "mean")]
            c = agg.loc[(m, f, "cross"), ("bacc", "mean")]
            t2.append({"Harmonization": m, "Features": f,
                       **{k: fmt(m, f, "cross", k) for k in ["acc", "precision", "recall", "f1", "bacc"]},
                       "BAcc 95% CI": f"[{100 * lo:.1f}, {100 * hi:.1f}]",
                       "AUC": fmt(m, f, "cross", "auc"),
                       "Within BAcc": f"{100 * w:.1f}", "Drop": f"{100 * (w - c):.1f}"})
    t2 = pd.DataFrame(t2).rename(columns={"acc": "Accuracy (%)", "precision": "Precision (%)", "recall": "Recall (%)",
                                          "f1": "F1 (%)", "bacc": "Balanced acc. (%)"})
    t2.to_csv(res / "table2_cross_mode.csv", index=False)
    out_lines += ["## Table 2. Cross-mode performance (train on one filter mode, test on another; mean ± sd over repeats)\n",
                  md(t2, index=False), "\n"]

    # ---- best-per-method compact table
    best = []
    for m in methods:
        sub = agg.xs("cross", level="cond").loc[m]
        f = sub[("bacc", "mean")].idxmax()
        best.append({"Harmonization": m, "Best features": f, "Cross BAcc": fmt(m, f, "cross", "bacc"),
                     "Late-fusion cross BAcc": fmt(m, "late", "cross", "bacc") if "late" in sub.index else ""})
    out_lines += ["## Best feature set per harmonization method (cross-mode balanced accuracy)\n",
                  md(pd.DataFrame(best), index=False), "\n"]

    # ---- deltas
    if len(deltas):
        d2 = deltas.copy()
        d2["Delta BAcc (pp)"] = d2.apply(lambda r: f"{100 * r.delta_bacc:+.1f} [{100 * r.ci_lo:+.1f}, {100 * r.ci_hi:+.1f}]", axis=1)
        piv = d2.pivot_table(index=["vs", "method"], columns="features", values="Delta BAcc (pp)", aggfunc="first")
        piv = piv[[f for f in feats if f in piv.columns]]
        out_lines += ["## Paired difference in cross-mode balanced accuracy (percentage points, 95% bootstrap CI)\n",
                      "A CI that excludes 0 indicates a difference unlikely to be due to which patients were sampled.\n",
                      md(piv), "\n"]

    # ---- direction matrix for late fusion
    for f in ("late", "cnn"):
        mat = per[per["features"] == f].groupby(["method", "train_mode", "test_mode"])["bacc"].mean().unstack("test_mode")
        mat = (100 * mat).round(1)
        mat.to_csv(res / f"direction_matrix_{f}.csv")
        out_lines += [f"## Balanced accuracy by direction ({f}; rows = train mode, columns = test mode)\n",
                      md(mat.loc[[m for m in methods if m in mat.index.get_level_values(0)]]), "\n"]

    # ---- device probe
    dp = pd.read_csv(res / "device_probe.csv")
    dpt = (100 * dp.groupby(["method", "features"])["mode_probe_acc"].mean().unstack("features")).round(1)
    dpt = dpt.loc[[m for m in methods if m in dpt.index]]
    dpt.to_csv(res / "device_probe_table.csv")
    out_lines += ["## Residual device information: filter-mode probe accuracy (%), chance = 33.3, lower is better\n",
                  md(dpt), "\n"]

    # ---- Table 3: computational cost
    tm = json.loads((res / "timing.json").read_text())
    dims = tm["_feature_dims"]
    t3 = []
    for m in methods:
        t = tm[m]
        t3.append({"Harmonization": m, "Fitted values": t["harmonizer_fitted_values"],
                   "Fit time (ms)": f"{1000 * t['fit_s']:.1f}" if t["fit_s"] is not None else "0",
                   "Harmonize (ms/img)": f"{1000 * t['harmonize_s_per_img']:.2f}" if t["harmonize_s_per_img"] is not None else "<0.2"})
    feat_cost = []
    t_none = tm[methods[0]]
    for f in ("lbp", "glcm", "cnn"):
        feat_cost.append({"Feature set": f, "Dims": dims[f],
                          "Extraction (ms/img)": f"{1000 * np.mean([tm[m][f + '_s_per_img'] for m in methods]):.1f}",
                          "Frozen params": f"{tm['_cnn_frozen_params']:,}" if f == "cnn" else "0",
                          "Trainable params": dims[f] + 1,
                          "Classifier train (s/fold)": f"{np.mean([tm[m]['clf_train_s'][f] for m in methods]):.3f}",
                          "Classifier test (ms/img)": f"{1000 * np.mean([tm[m]['clf_test_s_per_img'][f] for m in methods]):.3f}"})
    total = sum(dims.values())
    feat_cost.append({"Feature set": "early (concat)", "Dims": total, "Extraction (ms/img)": "sum of above",
                      "Frozen params": f"{tm['_cnn_frozen_params']:,}", "Trainable params": total + 1,
                      "Classifier train (s/fold)": f"{np.mean([tm[m]['clf_train_s']['early'] for m in methods]):.3f}",
                      "Classifier test (ms/img)": f"{1000 * np.mean([tm[m]['clf_test_s_per_img']['early'] for m in methods]):.3f}"})
    feat_cost.append({"Feature set": "late (3 models)", "Dims": total, "Extraction (ms/img)": "sum of above",
                      "Frozen params": f"{tm['_cnn_frozen_params']:,}", "Trainable params": total + 3,
                      "Classifier train (s/fold)": "sum of singles", "Classifier test (ms/img)": "sum of singles"})
    out_lines += ["## Table 3a. Harmonization cost (CPU)\n", md(pd.DataFrame(t3), index=False), "\n",
                  "## Table 3b. Feature and classifier cost (CPU, mean over methods)\n",
                  md(pd.DataFrame(feat_cost), index=False), "\n"]

    (res / "report.md").write_text("\n".join(out_lines), encoding="utf-8")
    make_figure(res, agg, ci, methods)
    print(f"wrote {res / 'report.md'}")
    return 0


def make_figure(res, agg, ci, methods):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = {"none": "None", "zscore": "Z-score", "minmax": "Min-max", "landmark": "Landmark\n(global)",
              "band_mean": "Band\nmean", "spectrum_correction": "Spectrum\ncorrection*",
              "band_landmark": "Band\nlandmark"}
    titles = {"cnn": "(a) Frozen ResNet18 features", "late": "(b) Late fusion (LBP + GLCM + ResNet18)"}
    feats = [f for f in ("cnn", "late") if (methods[0], f, "cross") in agg.index]
    fig, axes = plt.subplots(1, len(feats), figsize=(5.6 * len(feats), 3.9), sharey=True, squeeze=False)
    for ax, f in zip(axes[0], feats):
        x = np.arange(len(methods))
        w = [100 * agg.loc[(m, f, "within"), ("bacc", "mean")] for m in methods]
        c = [100 * agg.loc[(m, f, "cross"), ("bacc", "mean")] for m in methods]   # = Table 2
        err = np.array([[c[i] - 100 * ci[(m, f, "cross")][1], 100 * ci[(m, f, "cross")][2] - c[i]]
                        for i, m in enumerate(methods)]).T
        cross_colors = ["#c0504d" if m == "band_landmark" else "#1f4e79" for m in methods]
        ax.bar(x - 0.2, w, 0.4, label="Within mode", color="#b7c7d6")
        ax.bar(x + 0.2, c, 0.4, yerr=err, capsize=3, label="Cross mode (95% CI)", color=cross_colors,
               error_kw={"lw": 1})
        for xi, v, e in zip(x, c, err[1]):
            ax.text(xi + 0.2, v + e + 1, f"{v:.1f}", ha="center", va="bottom", fontsize=7)
        ax.axhline(50, color="grey", lw=0.8, ls="--")
        ax.text(-0.55, 50.8, "chance", ha="left", va="bottom", fontsize=7, color="grey")
        ax.set_xticks(x, [labels.get(m, m) for m in methods], fontsize=8)
        ax.set_title(titles.get(f, f), fontsize=10)
        ax.set_ylim(30, 100)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0][0].set_ylabel("Balanced accuracy (%)")
    from matplotlib.patches import Patch
    axes[0][0].legend(handles=[Patch(color="#b7c7d6", label="Within mode"),
                               Patch(color="#1f4e79", label="Cross mode, 95% CI"),
                               Patch(color="#c0504d", label="Cross mode, proposed")],
                      fontsize=8, loc="upper left", frameon=False)
    fig.text(0.01, 0.005, "* uses device (filter-mode) labels. Cross mode = mean of 6 train/test mode pairs, "
             "5x5-fold patient-grouped CV; error bars = patient-cluster bootstrap 95% CI.", fontsize=7, color="#444")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(res / f"fig_exp1_bacc.{ext}", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]) if len(sys.argv) > 1 else PROJECT / "results/exp1"))
