"""Experiment 1: filter-mode shift within KAUH (asthma vs normal).

Protocol (fixed before running; no hyper-parameter tuning)
  * Patients with asthma or normal diagnosis (32 / 35), excluded files dropped.
  * Repeated stratified patient-grouped K-fold (default 5 x 5). A test patient is never seen in
    training in ANY filter mode.
  * For every fold and every training mode s in {bell, diaphragm, extended}:
      - each harmonizer is fitted on the TRAINING patients' mode-s images only (label-free);
        spectrum_correction (paper 08) is fitted on the training patients' images of ALL modes,
        because it needs every target device (device labels, no diagnosis labels);
      - features (LBP, GLCM, frozen ResNet18) of the harmonized images;
      - classifiers trained on training patients' mode-s segments, tested on the test patients'
        segments of every mode t (t = s gives the within-mode reference).
  * Classifier: StandardScaler + L2 logistic regression, C = 0.1, class-balanced.
    Feature sets: lbp, glcm, cnn, early fusion (concatenation, "early"), late fusion
    (mean of the lbp, glcm and cnn probabilities, "late"), texture-only late fusion ("late_tex").
  * Decisions per recording: mean segment probability >= 0.5.
  * Device probe (repeat 0): the pooled test-fold features (every patient once, all modes) are used to
    predict the filter mode with patient-grouped 5-fold CV. Lower = less device information.

Writes results/exp1/{predictions.csv, device_probe.csv, timing.json, config.json}.
Then run exp1_report.py.

    python code/exp1_kauh_mode_shift.py                 # ~1-1.5 h on 8 CPU threads
    python code/exp1_kauh_mode_shift.py --repeats 1 --methods none band_landmark   # quick check
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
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

MODES = ("bell", "diaphragm", "extended")
SINGLE = ("lbp", "glcm", "cnn")
C_REG = 0.1


def make_clf():
    return make_pipeline(StandardScaler(), LogisticRegression(C=C_REG, max_iter=5000, class_weight="balanced"))


def fit_predict(Xtr, ytr, Xte_by_mode):
    t = time.perf_counter()
    model = make_clf().fit(Xtr, ytr)
    train_s = time.perf_counter() - t
    t = time.perf_counter()
    out = {m: model.predict_proba(X)[:, 1] for m, X in Xte_by_mode.items()}
    n_te = sum(len(X) for X in Xte_by_mode.values())
    return out, train_s, (time.perf_counter() - t) / max(n_te, 1)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--store", type=Path, default=PROJECT / "features/kauh_logmel")
    ap.add_argument("--methods", nargs="+", default=METHODS)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", type=Path, default=PROJECT / "results/exp1")
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    idx, images = load_store(args.store, "y_asthma_vs_normal == y_asthma_vs_normal")   # drop NaN labels
    idx["y"] = idx["y_asthma_vs_normal"].astype(int)
    images = np.stack(images)
    pats = idx.drop_duplicates("patient_id")[["patient_id", "y"]].reset_index(drop=True)
    print(f"{len(pats)} patients ({pats['y'].sum()} asthma), {idx['recording_id'].nunique()} recordings, "
          f"{len(idx)} segments", flush=True)

    cnn = CNNExtractor()
    pred_rows, probe_feats = [], {}
    timing = {m: {"fit_s": [], "harmonize_s_per_img": [], "lbp_s_per_img": [], "glcm_s_per_img": [],
                  "cnn_s_per_img": [], "clf_train_s": {}, "clf_test_s_per_img": {}} for m in args.methods}
    harm_params = {}
    cache_fixed: dict[str, dict] = {}   # methods without a fitted state: features computed once

    t_start = time.perf_counter()
    for rep in range(args.repeats):
        cv = StratifiedGroupKFold(args.folds, shuffle=True, random_state=args.seed + rep)
        for fold, (tr_p, te_p) in enumerate(cv.split(pats, pats["y"], pats["patient_id"])):
            tr_ids, te_ids = set(pats["patient_id"][tr_p]), set(pats["patient_id"][te_p])
            is_tr = idx["patient_id"].isin(tr_ids).to_numpy()
            is_te = idx["patient_id"].isin(te_ids).to_numpy()
            for method in args.methods:
                h_proto = Harmonizer(method)
                fixed = method in ("none", "zscore", "minmax")
                for s in MODES:
                    if fixed:
                        if method not in cache_fixed:
                            h = Harmonizer(method)
                            hz = h.transform_many(list(images))
                            feats, secs = extract_all(hz, h, SINGLE, cnn)
                            cache_fixed[method] = feats
                            for k, v in secs.items():
                                timing[method][f"{k}_s_per_img"].append(v)
                        F_all = cache_fixed[method]
                        harm_params[method] = 0
                    else:
                        h = Harmonizer(method)
                        if h.needs_device:
                            fit_sel = is_tr                                    # all modes, training patients
                            devs = idx["filter_mode"].to_numpy()[fit_sel]
                        else:
                            fit_sel = is_tr & (idx["filter_mode"] == s).to_numpy()
                            devs = None
                        t = time.perf_counter()
                        h.fit(list(images[fit_sel]), devs)
                        timing[method]["fit_s"].append(time.perf_counter() - t)
                        harm_params[method] = int(sum(np.size(v) if not isinstance(v, dict) else
                                                      sum(np.size(x) for x in v.values())
                                                      for v in h.state.values()))
                        need = (is_tr & (idx["filter_mode"] == s).to_numpy()) | is_te
                        sel = np.flatnonzero(need)
                        t = time.perf_counter()
                        hz = h.transform_many(list(images[sel]),
                                              list(idx["filter_mode"].to_numpy()[sel]) if h.needs_device else None)
                        timing[method]["harmonize_s_per_img"].append((time.perf_counter() - t) / len(sel))
                        feats, secs = extract_all(hz, h, SINGLE, cnn)
                        for k, v in secs.items():
                            timing[method][f"{k}_s_per_img"].append(v)
                        F_all = {k: np.full((len(idx), v.shape[1]), np.nan, dtype=np.float32) for k, v in feats.items()}
                        for k, v in feats.items():
                            F_all[k][sel] = v

                    tr_rows = np.flatnonzero(is_tr & (idx["filter_mode"] == s).to_numpy())
                    te_rows = {t_: np.flatnonzero(is_te & (idx["filter_mode"] == t_).to_numpy()) for t_ in MODES}
                    ytr = idx["y"].to_numpy()[tr_rows]
                    fsets = {k: [k] for k in SINGLE} | {"early": list(SINGLE)}
                    probs = {}
                    for name, parts in fsets.items():
                        X = np.hstack([F_all[p] for p in parts])
                        probs[name], tr_s, te_s = fit_predict(X[tr_rows], ytr, {t_: X[r] for t_, r in te_rows.items()})
                        timing[method]["clf_train_s"].setdefault(name, []).append(tr_s)
                        timing[method]["clf_test_s_per_img"].setdefault(name, []).append(te_s)
                    probs["late"] = {t_: np.mean([probs[k][t_] for k in SINGLE], axis=0) for t_ in MODES}
                    probs["late_tex"] = {t_: np.mean([probs[k][t_] for k in ("lbp", "glcm")], axis=0) for t_ in MODES}

                    for name, by_mode in probs.items():
                        for t_, r in te_rows.items():
                            seg = idx.iloc[r].assign(prob=by_mode[t_])
                            rec = seg.groupby("recording_id").agg(patient_id=("patient_id", "first"),
                                                                  y=("y", "first"), prob=("prob", "mean"))
                            for rid, row in rec.iterrows():
                                pred_rows.append((rep, fold, method, s, t_, name, rid, row["patient_id"],
                                                  int(row["y"]), float(row["prob"])))

                    if rep == 0:   # pooled test features for the device probe
                        store = probe_feats.setdefault((method, s), {k: np.full_like(v, np.nan) for k, v in F_all.items()})
                        te_all = np.flatnonzero(is_te)
                        for k in store:
                            store[k][te_all] = F_all[k][te_all]
            el = time.perf_counter() - t_start
            done = rep * args.folds + fold + 1
            print(f"repeat {rep} fold {fold} done | {el / 60:.1f} min elapsed, "
                  f"~{el / done * (args.repeats * args.folds - done) / 60:.0f} min left", flush=True)

    pred = pd.DataFrame(pred_rows, columns=["repeat", "fold", "method", "train_mode", "test_mode", "features",
                                            "recording_id", "patient_id", "y", "prob"])
    pred.to_csv(args.out / "predictions.csv", index=False)

    # ---- device probe on pooled test features (repeat 0)
    probe_rows = []
    y_mode = idx["filter_mode"].to_numpy()
    groups = idx["patient_id"].to_numpy()
    for (method, s), F in probe_feats.items():
        for name, parts in ({k: [k] for k in SINGLE} | {"lbp+glcm": ["lbp", "glcm"], "early": list(SINGLE)}).items():
            X = np.hstack([F[p] for p in parts])
            pr = np.empty(len(X), dtype=object)
            for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=args.seed).split(X, y_mode, groups):
                pr[te] = make_clf().fit(X[tr], y_mode[tr]).predict(X[te])
            probe_rows.append({"method": method, "train_mode": s, "features": name,
                               "mode_probe_acc": float((pr == y_mode).mean())})
    pd.DataFrame(probe_rows).to_csv(args.out / "device_probe.csv", index=False)

    summary = {}
    for m, t in timing.items():
        summary[m] = {k: (float(np.mean(v)) if isinstance(v, list) and v else
                          {kk: float(np.mean(vv)) for kk, vv in v.items()} if isinstance(v, dict) else None)
                      for k, v in t.items()}
        summary[m]["harmonizer_fitted_values"] = harm_params.get(m)
    summary["_cnn_frozen_params"] = cnn.n_params
    summary["_feature_dims"] = {k: int(v.shape[1]) for k, v in next(iter(probe_feats.values())).items()}
    (args.out / "timing.json").write_text(json.dumps(summary, indent=2))
    cfg = {k: (_rel(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}  # project-relative paths
    cfg.update({"classifier": f"StandardScaler + LogisticRegression(C={C_REG}, class_weight=balanced)",
                "decision": "mean segment probability per recording >= 0.5",
                "n_patients": int(len(pats)), "n_asthma": int(pats["y"].sum()),
                "minutes": (time.perf_counter() - t_start) / 60})
    (args.out / "config.json").write_text(json.dumps(cfg, indent=2))
    print(f"done in {cfg['minutes']:.1f} min -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
