"""Experiment 2: cross-dataset shift, KAUH <-> Asthma Detection Dataset V2 (asthma vs normal).

Data
  * KAUH: asthma / normal patients, all three filter modes (excluded files dropped): 67 patients.
  * V2 "clean": V2 asthma / healthy clips (>= 5 s) that are NOT copies of KAUH audio. A spectral
    fingerprint (find_duplicates_spectral.py) shows that 260 of the 262 4 kHz V2 asthma clips are cut
    from KAUH recordings; keeping them would put KAUH training audio into the V2 test set.
    Clusters for splits/bootstrap: KAUH patient; V2 filename group P<n> within class, merged where two groups
    contain clips of the same ICBHI subject (results/v2_sources.csv from v2_sources.py).
  * V2 "naive": all V2 asthma / healthy clips (>= 5 s), KAUH copies included. Used only to show what
    the leakage does to a cross-dataset score.

Scenarios (fixed before running; same classifier and features as Experiment 1, no tuning)
  KtoV        train on all KAUH, test on V2 clean
  VtoK        train on V2 clean, test on all KAUH
  KtoV_naive  train on all KAUH, test on V2 naive (leakage illustration)
  K_within    KAUH, patient-grouped stratified 5-fold CV (repeats --k-repeats), all modes pooled
  V_within    V2 clean, group-wise stratified 5-fold CV (repeats --v-repeats)
Harmonizers are fitted on the training images only. spectrum_correction needs device labels and every
test device at fit time, so in the cross-dataset scenarios it is fitted on the training images plus the
UNLABELLED test images (transductive; devices = KAUH filter mode / V2 sample rate). It is reported as a
device-aware reference, not as a training-free deployable method.

Dataset probe: with harmonizers fitted on KAUH (as in KtoV), how well does each feature set predict the
dataset (KAUH vs V2 clean)? Grouped 5-fold CV, balanced accuracy; lower = less dataset information.

Writes results/exp2/{predictions.csv, dataset_probe.csv, data_summary.csv, timing.json, config.json}.
    python code/exp2_cross_dataset.py
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp1_kauh_mode_shift import SINGLE, make_clf  # noqa: E402
from features import CNNExtractor, extract_all  # noqa: E402
from harmonize import METHODS, Harmonizer  # noqa: E402
from store import load_store  # noqa: E402

PROJECT = Path(__file__).resolve().parents[1]

def _rel(p: Path) -> str:
    """Path relative to the project folder (no machine-specific prefix in config.json)."""
    try:
        return p.resolve().relative_to(PROJECT).as_posix()
    except ValueError:
        return p.as_posix()

FSETS = {k: [k] for k in SINGLE} | {"early": list(SINGLE)}


def load_data(kauh_store: Path, v2_store: Path) -> tuple[pd.DataFrame, np.ndarray]:
    k, ki = load_store(kauh_store, "y_asthma_vs_normal == y_asthma_vs_normal")
    k = k.assign(domain="KAUH", device="KAUH_" + k["filter_mode"], kauh_copy=False, cluster=k["patient_id"])
    v, vi = load_store(v2_store, "y_asthma_vs_normal == y_asthma_vs_normal")
    v = v.assign(domain="V2", device="V2_" + v["sample_rate"].astype(str),
                 kauh_copy=v["kauh_copy_of"].fillna("").astype(str) != "", cluster=v["patient_id"])
    src = PROJECT / "results/v2_sources.csv"       # P-groups merged where they share a traced ICBHI subject
    if src.exists():
        cmap = pd.read_csv(src).set_index("recording_id")["cluster"]
        v["cluster"] = v["recording_id"].map(cmap).fillna(v["cluster"])
    cols = ["domain", "device", "cluster", "recording_id", "segment_id", "kauh_copy", "y_asthma_vs_normal"]
    idx = pd.concat([k[cols], v[cols]], ignore_index=True)
    idx["y"] = idx["y_asthma_vs_normal"].astype(int)
    return idx, np.stack(list(ki) + list(vi))


class FeatureCache:
    """Harmonize (fit on `fit` rows) and extract features for `rows`; fixed methods are computed once."""

    def __init__(self, idx, images, cnn):
        self.idx, self.images, self.cnn = idx, images, cnn
        self.fixed: dict[str, dict] = {}
        self.timing: dict[str, dict] = {}

    def get(self, method: str, fit: np.ndarray, rows: np.ndarray) -> dict[str, np.ndarray]:
        t_rec = self.timing.setdefault(method, {"fit_s": [], "harmonize_s_per_img": [], "n_fitted_values": 0})
        if method in ("none", "zscore", "minmax"):
            if method not in self.fixed:
                h = Harmonizer(method)
                self.fixed[method], _ = extract_all(h.transform_many(list(self.images)), h, SINGLE, self.cnn)
            return {k: v[rows] for k, v in self.fixed[method].items()}
        h = Harmonizer(method)
        dev = self.idx["device"].to_numpy()
        t = time.perf_counter()
        h.fit(list(self.images[fit]), dev[fit] if h.needs_device else None)
        t_rec["fit_s"].append(time.perf_counter() - t)
        t_rec["n_fitted_values"] = int(sum(np.size(v) if not isinstance(v, dict) else
                                           sum(np.size(x) for x in v.values()) for v in h.state.values()))
        t = time.perf_counter()
        hz = h.transform_many(list(self.images[rows]), list(dev[rows]) if h.needs_device else None)
        t_rec["harmonize_s_per_img"].append((time.perf_counter() - t) / len(rows))
        feats, _ = extract_all(hz, h, SINGLE, self.cnn)
        return feats


def predict(F: dict, tr: np.ndarray, te: np.ndarray, y: np.ndarray) -> dict[str, np.ndarray]:
    """F holds features for rows tr ++ te (in that order). Returns segment probabilities per feature set."""
    n = len(tr)
    out = {}
    for name, parts in FSETS.items():
        X = np.hstack([F[p] for p in parts])
        out[name] = make_clf().fit(X[:n], y[tr]).predict_proba(X[n:])[:, 1]
    out["late"] = np.mean([out[k] for k in SINGLE], axis=0)
    out["late_tex"] = np.mean([out[k] for k in ("lbp", "glcm")], axis=0)
    return out


def to_rows(idx, te, probs, scenario, rep, fold, method):
    rows = []
    seg = idx.iloc[te]
    for name, p in probs.items():
        rec = seg.assign(prob=p).groupby("recording_id").agg(
            cluster=("cluster", "first"), domain=("domain", "first"), device=("device", "first"),
            kauh_copy=("kauh_copy", "first"), y=("y", "first"), prob=("prob", "mean"))
        for rid, r in rec.iterrows():
            rows.append((scenario, rep, fold, method, name, rid, r["cluster"], r["domain"], r["device"],
                         bool(r["kauh_copy"]), int(r["y"]), float(r["prob"])))
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kauh-store", type=Path, default=PROJECT / "features/kauh_logmel")
    ap.add_argument("--v2-store", type=Path, default=PROJECT / "features/v2_logmel")
    ap.add_argument("--methods", nargs="+", default=METHODS)
    ap.add_argument("--k-repeats", type=int, default=1)
    ap.add_argument("--v-repeats", type=int, default=5)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", type=Path, default=PROJECT / "results/exp2")
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    idx, images = load_data(args.kauh_store, args.v2_store)
    y = idx["y"].to_numpy()
    K = np.flatnonzero(idx["domain"] == "KAUH")
    V_all = np.flatnonzero(idx["domain"] == "V2")
    V = np.flatnonzero((idx["domain"] == "V2") & ~idx["kauh_copy"])
    summ = (idx.assign(part=np.where(idx["domain"] == "KAUH", "KAUH",
                                     np.where(idx["kauh_copy"], "V2 KAUH-copy", "V2 clean")))
            .groupby(["part", "y"]).agg(segments=("segment_id", "size"), recordings=("recording_id", "nunique"),
                                        clusters=("cluster", "nunique")))
    summ.to_csv(args.out / "data_summary.csv")
    print(summ.to_string(), flush=True)

    cnn = CNNExtractor()
    fc = FeatureCache(idx, images, cnn)
    pred, probe_rows = [], []
    t0 = time.perf_counter()

    for method in args.methods:
        sc = method == "spectrum_correction"
        # ---- cross-dataset: train KAUH -> test V2 clean and V2 naive (shared fit)
        rows = np.concatenate([K, V_all])
        F = fc.get(method, rows if sc else K, rows)
        nK = len(K)
        pos = {r: i for i, r in enumerate(rows)}
        for scen, te in (("KtoV", V), ("KtoV_naive", V_all)):
            sel = np.concatenate([np.arange(nK), [pos[r] for r in te]])
            probs = predict({k: v[sel] for k, v in F.items()}, K, te, y)
            pred += to_rows(idx, te, probs, scen, 0, 0, method)
        # dataset probe on KAUH-fitted features: KAUH vs V2 clean
        sel = np.concatenate([np.arange(nK), [pos[r] for r in V]])
        dom = (idx["domain"].to_numpy()[np.concatenate([K, V])] == "V2").astype(int)
        grp = idx["cluster"].to_numpy()[np.concatenate([K, V])]
        for name, parts in (FSETS | {"lbp+glcm": ["lbp", "glcm"]}).items():
            X = np.hstack([F[p][sel] for p in parts])
            pr = np.empty(len(X), dtype=int)
            for a, b in StratifiedGroupKFold(5, shuffle=True, random_state=args.seed).split(X, dom, grp):
                pr[b] = make_clf().fit(X[a], dom[a]).predict(X[b])
            probe_rows.append({"method": method, "features": name,
                               "dataset_probe_bacc": balanced_accuracy_score(dom, pr)})

        # ---- cross-dataset: train V2 clean -> test KAUH
        rows = np.concatenate([V, K])
        F = fc.get(method, rows if sc else V, rows)
        probs = predict(F, V, K, y)
        pred += to_rows(idx, K, probs, "VtoK", 0, 0, method)

        # ---- within-dataset references
        for scen, D, reps in (("K_within", K, args.k_repeats), ("V_within", V, args.v_repeats)):
            pats = idx.iloc[D].drop_duplicates("cluster")[["cluster", "y"]].reset_index(drop=True)
            for rep in range(reps):
                cv = StratifiedGroupKFold(5, shuffle=True, random_state=args.seed + rep)
                for fold, (a, b) in enumerate(cv.split(pats, pats["y"], pats["cluster"])):
                    tr_c, te_c = set(pats["cluster"][a]), set(pats["cluster"][b])
                    cl = idx["cluster"].to_numpy()[D]
                    tr, te = D[np.isin(cl, list(tr_c))], D[np.isin(cl, list(te_c))]
                    rows = np.concatenate([tr, te])
                    F = fc.get(method, rows if sc else tr, rows)
                    probs = predict(F, tr, te, y)
                    pred += to_rows(idx, te, probs, scen, rep, fold, method)
        print(f"{method} done | {(time.perf_counter() - t0) / 60:.1f} min", flush=True)

    cols = ["scenario", "repeat", "fold", "method", "features", "recording_id", "patient_id", "domain", "device",
            "kauh_copy", "y", "prob"]
    pd.DataFrame(pred, columns=cols).to_csv(args.out / "predictions.csv", index=False)
    pd.DataFrame(probe_rows).to_csv(args.out / "dataset_probe.csv", index=False)
    timing = {m: {"fit_s": float(np.mean(t["fit_s"])) if t["fit_s"] else 0.0,
                  "harmonize_s_per_img": float(np.mean(t["harmonize_s_per_img"])) if t["harmonize_s_per_img"] else 0.0,
                  "n_fitted_values": t["n_fitted_values"]} for m, t in fc.timing.items()}
    (args.out / "timing.json").write_text(json.dumps(timing, indent=2))
    cfg = {k: (_rel(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}  # project-relative paths
    cfg["minutes"] = (time.perf_counter() - t0) / 60
    (args.out / "config.json").write_text(json.dumps(cfg, indent=2))
    print(f"done in {cfg['minutes']:.1f} min -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
