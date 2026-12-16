"""Label-free test-time threshold calibration of the recording-level decision (post hoc, no retraining).

Under a dataset or device shift the classifier's scores move as a whole, so the fixed 0.5 threshold
(the operating point of a class-balanced logistic regression) ends up in the wrong place: in Experiment 2
the harmonized models are very specific but miss asthma (recall 0.5-0.6). Every rule below sets the
threshold from the UNLABELLED test batch only (one batch = the recordings scored by one trained model:
one fold / direction / scenario), so it can be applied at deployment once a batch of recordings from the
new site is available. Test labels are never used, except by the `oracle` row, which is an upper bound.

  fixed   threshold 0.5 (what Tables 5-7 report)
  prior   prevalence matching: flag the top pi_src fraction of the batch as asthma, pi_src = asthma
          fraction of the training recordings (assumes the new site has the same prevalence)
  em      Saerens-Latinne-Decaestecker EM: estimate the test prevalence from the batch, re-weight the
          posteriors (the balanced classifier's implicit prior is 0.5), decide at 0.5
  gmm     two-component Gaussian mixture on logit(score) of the batch; a recording is asthma if the
          upper component is more probable (prior-free; falls back to 0.5 if the mixture is degenerate)
  src_youden / src_sens90
          operating point fixed in advance on SOURCE data: Youden-optimal threshold, or the highest
          threshold that still gives >= 90 % sensitivity, on out-of-fold predictions of training-side
          recordings (Exp. 1: within-mode CV predictions of the other folds' patients; Exp. 2/3: the
          within-source-dataset CV of the same method and features). Uses source labels only.
  oracle  Youden-optimal threshold chosen on the test labels (NOT deployable; shows the headroom)

Metrics are recomputed exactly as in exp1_report / exp2_report (same grouping, same paired cluster
bootstrap), with the calibrated decision in place of p >= 0.5.

    python code/threshold_calibration.py exp1        # results/exp1/predictions.csv -> results/calibration/
    python code/threshold_calibration.py exp2
    python code/threshold_calibration.py exp3
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve
from sklearn.mixture import GaussianMixture

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp1_report as e1  # noqa: E402
from exp1_report import METHOD_ORDER, md, metrics  # noqa: E402

PROJECT = Path(__file__).resolve().parents[1]
RULES = ["fixed", "prior", "em", "gmm", "src_youden", "src_sens90", "oracle"]
EPS = 1e-6


def logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def source_threshold(ys: np.ndarray, ps: np.ndarray, target: str) -> float:
    if ys is None or len(set(ys)) < 2:
        return 0.5
    fpr, tpr, thr = roc_curve(ys, ps)
    thr = np.minimum(thr, 1.0)
    if target == "youden":
        return float(thr[np.argmax(tpr - fpr)])
    return float(thr[np.flatnonzero(tpr >= 0.90)[0]])        # highest threshold reaching 90 % sensitivity


def decide(p: np.ndarray, rule: str, pi_src: float, y: np.ndarray | None = None, src=None) -> np.ndarray:
    """Binary decisions for one test batch of recording scores p (src = (y, p) of the source pool)."""
    if rule.startswith("src_"):
        ys, ps = src if src is not None else (None, None)
        return p >= source_threshold(ys, ps, "youden" if rule == "src_youden" else "sens90")
    if rule == "fixed" or len(p) < 2:
        return p >= 0.5
    if rule == "prior":
        k = int(round(pi_src * len(p)))
        order = np.argsort(-p, kind="stable")
        out = np.zeros(len(p), bool)
        out[order[:k]] = True
        return out
    if rule == "em":
        pi = 0.5
        for _ in range(200):
            a = pi / 0.5 * p
            q = a / (a + (1 - pi) / 0.5 * (1 - p))
            new = float(np.clip(q.mean(), 1e-3, 1 - 1e-3))
            if abs(new - pi) < 1e-6:
                break
            pi = new
        a = pi / 0.5 * p
        return a / (a + (1 - pi) / 0.5 * (1 - p)) >= 0.5
    if rule == "gmm":
        z = logit(p).reshape(-1, 1)
        if len(p) < 4 or np.std(z) < 1e-3:
            return p >= 0.5
        g = GaussianMixture(2, covariance_type="full", reg_covar=1e-2, n_init=3, random_state=0).fit(z)
        hi = int(np.argmax(g.means_.ravel()))
        sep = abs(np.diff(g.means_.ravel())[0]) / np.sqrt(g.covariances_.ravel().max())
        if sep < 1.0 or min(g.weights_) < 0.05:          # no clear second mode: keep the default
            return p >= 0.5
        return g.predict_proba(z)[:, hi] >= 0.5
    if rule == "oracle":
        if len(set(y)) < 2:
            return p >= 0.5
        fpr, tpr, thr = roc_curve(y, p)
        t = thr[np.argmax(tpr - fpr)]
        return p >= t
    raise ValueError(rule)


# ---------------------------------------------------------------- per-experiment settings
def setup(exp: str):
    res = PROJECT / "results" / exp
    pred = pd.read_csv(res / "predictions.csv")
    if exp == "exp1":
        batch = ["repeat", "fold", "method", "train_mode", "test_mode", "features"]
        pred["scenario"] = np.where(pred["train_mode"] == pred["test_mode"], "within", "cross")
        # training prevalence = asthma fraction of the recordings of the training patients (same mode)
        pred["pi_src"] = pred.drop_duplicates("recording_id")["y"].mean()
        scen = ["cross", "within"]
        group = ["repeat", "train_mode", "test_mode"]          # Table 5 statistic
        boot = e1.Bootstrap(pred["patient_id"].unique())
        return res, pred, batch, scen, group, boot
    batch = ["scenario", "repeat", "fold", "method", "features"]
    one = pred[pred["method"] == "none"].drop_duplicates(["scenario", "recording_id"])
    prev = {"KAUH": None, "V2": None, "SPR": None}
    for dom in prev:
        d = one[(one["domain"] == dom) & ~one.get("kauh_copy", pd.Series(False, index=one.index)).astype(bool)]
        prev[dom] = d.drop_duplicates("recording_id")["y"].mean() if len(d) else np.nan
    src = {"KtoV": "KAUH", "KtoV_naive": "KAUH", "VtoK": "V2", "K_within": "KAUH", "V_within": "V2",
           "KtoS": "KAUH", "StoK": "SPR", "S_within": "SPR", "VtoS": "V2", "StoV": "SPR"}
    pred["pi_src"] = pred["scenario"].map(lambda s: prev[src[s]])
    import exp2_report as e2
    if "kauh_copy" in pred:
        pred["patient_id"] = np.where(pred["kauh_copy"], pred["patient_id"] + "_kauhcopy", pred["patient_id"])
    else:
        pred["kauh_copy"] = False
    st = pred.drop_duplicates("patient_id").set_index("patient_id")
    boot = e2.Boot(st["domain"] + "_" + st["y"].astype(str) + "_" + st["kauh_copy"].astype(str))
    scen = [s for s in ["KtoV", "VtoK", "KtoS", "StoK", "VtoS", "StoV", "K_within", "V_within", "S_within"]
            if s in set(pred["scenario"])]
    return res, pred, batch, scen, ["scenario", "repeat"], boot


WITHIN_OF = {"KtoV": "K_within", "KtoV_naive": "K_within", "KtoS": "K_within", "VtoK": "V_within",
             "VtoS": "V_within", "StoK": "S_within", "StoV": "S_within"}


def source_pools(exp: str, pred: pd.DataFrame):
    """Return f(batch key dict) -> (y, p) of source out-of-fold predictions; never touches the test batch."""
    if exp == "exp1":
        w = pred[pred["train_mode"] == pred["test_mode"]]
        G = {k: d for k, d in w.groupby(["repeat", "method", "features", "train_mode"])}

        def f(k):
            d = G[(k["repeat"], k["method"], k["features"], k["train_mode"])]
            d = d[d["fold"] != k["fold"]]                      # patients of the other folds = training side
            return d["y"].to_numpy(), d["prob"].to_numpy()
        return f
    G = {k: d for k, d in pred.groupby(["scenario", "method", "features"])}

    def f(k):
        s = k["scenario"]
        if s in WITHIN_OF:                                     # model trained on the whole source dataset
            d = G.get((WITHIN_OF[s], k["method"], k["features"]))
        else:                                                  # within-dataset CV: other folds, same repeat
            d = G[(s, k["method"], k["features"])]
            d = d[(d["repeat"] == k["repeat"]) & (d["fold"] != k["fold"])]
        return (None, None) if d is None else (d["y"].to_numpy(), d["prob"].to_numpy())
    return f


class RecallBoot:
    """Same resamples as `boot`, but the statistic is recall (or specificity) averaged like the BAcc."""

    def __init__(self, boot, group):
        self.b, self.group = boot, group

    def stat(self, d, W, which):
        vals = []
        for _, g in d.groupby(self.group):
            w = W[:, g["patient_id"].map(self.b.pid).to_numpy()]
            y, yhat = g["y"].to_numpy() == 1, g["prob"].to_numpy() >= 0.5
            with np.errstate(invalid="ignore", divide="ignore"):
                v = (w @ (yhat & y)) / (w @ y) if which == "recall" else (w @ (~yhat & ~y)) / (w @ ~y)
            vals.append(v)
        return np.nanmean(np.vstack(vals), axis=0)

    def ci(self, d, other=None, which="recall"):
        ones = np.ones((1, self.b.W.shape[1]))
        pt, bs = self.stat(d, ones, which)[0], self.stat(d, self.b.W, which)
        if other is not None:
            pt -= self.stat(other, ones, which)[0]
            bs = bs - self.stat(other, self.b.W, which)
        lo, hi = np.nanpercentile(bs, [2.5, 97.5])
        return pt, lo, hi


def main(exp: str) -> int:
    res, pred, batch, scen, group, boot = setup(exp)
    out_dir = PROJECT / "results/calibration"
    out_dir.mkdir(parents=True, exist_ok=True)

    parts = []
    pools = source_pools(exp, pred)
    for key, d in pred.groupby(batch, sort=False):
        p, y = d["prob"].to_numpy(), d["y"].to_numpy()
        src = pools(dict(zip(batch, key)))
        for rule in RULES:
            parts.append(d.assign(rule=rule, prob=decide(p, rule, d["pi_src"].iat[0], y, src).astype(float)))
    cal = pd.concat(parts, ignore_index=True)

    # ---- point metrics (same averaging as the experiment reports)
    rows = []
    gcols = ["rule", "scenario", "method", "features"]
    for k, d in cal.groupby(gcols + [c for c in group if c != "scenario"]):
        rows.append(dict(zip(gcols + [c for c in group if c != "scenario"], k),
                         **{m: v for m, v in metrics(d["y"].to_numpy(), d["prob"].to_numpy()).items() if m != "auc"}))
    per = pd.DataFrame(rows)
    mcols = ["acc", "precision", "recall", "specificity", "f1", "bacc"]
    agg = per.groupby(gcols)[mcols].mean().reset_index()
    agg.to_csv(out_dir / f"{exp}_metrics.csv", index=False)

    # ---- CIs and paired deltas vs the fixed threshold (late fusion, every method)
    rb = RecallBoot(boot, group)
    if exp != "exp1":                                      # exp2_report's Boot fixes its own grouping
        rb.group = ["scenario", "repeat"]
    cross_s = {"exp1": ["cross"], "exp2": ["KtoV", "VtoK"], "exp3": ["KtoS", "StoK"]}[exp]
    G = {k: d for k, d in cal.groupby(["rule", "scenario", "method", "features"])}
    lines, delta_rows = [], []
    for f in ("late", "early", "cnn", "lbp"):
        for m in METHOD_ORDER:
            for s in cross_s + (["cross_mean"] if len(cross_s) > 1 else []):
                def get(rule):
                    if s == "cross_mean":
                        return pd.concat([G[(rule, c, m, f)] for c in cross_s])
                    return G.get((rule, s, m, f))
                base = get("fixed")
                if base is None:
                    continue
                for rule in RULES:
                    d = get(rule)
                    b_pt, b_lo, b_hi = boot.ci(d)
                    r_pt, r_lo, r_hi = rb.ci(d, which="recall")
                    s_pt, _, _ = rb.ci(d, which="spec")
                    row = {"features": f, "method": m, "scenario": s, "rule": rule,
                           "bacc": b_pt, "bacc_lo": b_lo, "bacc_hi": b_hi,
                           "recall": r_pt, "recall_lo": r_lo, "recall_hi": r_hi, "specificity": s_pt}
                    if rule != "fixed":
                        db = boot.ci(d, base)
                        dr = rb.ci(d, base, which="recall")
                        row |= {"d_bacc": db[0], "d_bacc_lo": db[1], "d_bacc_hi": db[2],
                                "d_recall": dr[0], "d_recall_lo": dr[1], "d_recall_hi": dr[2]}
                    delta_rows.append(row)
    dl = pd.DataFrame(delta_rows)
    dl.to_csv(out_dir / f"{exp}_calibration_ci.csv", index=False)

    def pct(v, lo=None, hi=None):
        return f"{100 * v:.1f}" if lo is None else f"{100 * v:.1f} [{100 * lo:.1f}, {100 * hi:.1f}]"

    lines.append(f"# Test-time threshold calibration: {exp}\n")
    for s in dl["scenario"].unique():
        t = dl[(dl["features"] == "late") & (dl["scenario"] == s)].copy()
        tab = pd.DataFrame({
            "Method": t["method"], "Rule": t["rule"],
            "BAcc": [pct(*r) for r in t[["bacc", "bacc_lo", "bacc_hi"]].to_numpy()],
            "Recall": [pct(*r) for r in t[["recall", "recall_lo", "recall_hi"]].to_numpy()],
            "Specificity": [pct(v) for v in t["specificity"]],
            "dBAcc vs fixed": ["" if np.isnan(a) else pct(a, b, c) for a, b, c in
                               t[["d_bacc", "d_bacc_lo", "d_bacc_hi"]].to_numpy()],
            "dRecall vs fixed": ["" if np.isnan(a) else pct(a, b, c) for a, b, c in
                                 t[["d_recall", "d_recall_lo", "d_recall_hi"]].to_numpy()]})
        lines += [f"## {s}, late fusion\n", md(tab, index=False), ""]
    (out_dir / f"{exp}_report.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "exp2"))
