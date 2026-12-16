"""Experiment 3: cross-dataset shift KAUH (adults, Littmann 3200, Jordan) <-> SPRSound (children, Yunting II,
Shanghai), asthma vs normal. Same features, classifier, harmonizers and decision rule as Experiments 1-2.

Data
  * KAUH: 67 asthma / normal patients, all three filter modes (excluded copies dropped).
  * SPR: SPRSound 2022-2024 recordings of patients labelled Asthma or Control group in the release's patient
    summaries (sprsound_manifest.py; poor-quality and duplicate recordings excluded). Cluster = patient.
Scenarios (fixed before running)
  KtoS      train on all KAUH, test on all SPR
  StoK      train on all SPR,  test on all KAUH
  K_within  KAUH patient-grouped stratified 5-fold CV (1 repeat; also the source pool for calibration)
  S_within  SPR patient-grouped stratified 5-fold CV (--s-repeats)
spectrum_correction is fitted transductively (train + unlabelled test; device = KAUH filter mode / SPR).
Dataset probe: KAUH vs SPR from KAUH-fitted features, grouped 5-fold CV, balanced accuracy.

Writes results/exp3/{predictions.csv, dataset_probe.csv, data_summary.csv, timing.json, config.json}.
    python code/exp3_sprsound.py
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
from exp1_kauh_mode_shift import make_clf  # noqa: E402
from exp2_cross_dataset import FSETS, FeatureCache, predict, to_rows  # noqa: E402
from features import CNNExtractor  # noqa: E402
from harmonize import METHODS  # noqa: E402
from store import load_store  # noqa: E402

PROJECT = Path(__file__).resolve().parents[1]

def _rel(p: Path) -> str:
    """Path relative to the project folder (no machine-specific prefix in config.json)."""
    try:
        return p.resolve().relative_to(PROJECT).as_posix()
    except ValueError:
        return p.as_posix()



def load_data(kauh_store: Path, spr_store: Path) -> tuple[pd.DataFrame, np.ndarray]:
    k, ki = load_store(kauh_store, "y_asthma_vs_normal == y_asthma_vs_normal")
    k = k.assign(domain="KAUH", device="KAUH_" + k["filter_mode"], kauh_copy=False, cluster=k["patient_id"])
    s, si = load_store(spr_store, "y_asthma_vs_normal == y_asthma_vs_normal")
    s = s.assign(domain="SPR", device="SPR", kauh_copy=False, cluster=s["patient_id"])
    cols = ["domain", "device", "cluster", "recording_id", "segment_id", "kauh_copy", "y_asthma_vs_normal"]
    idx = pd.concat([k[cols], s[cols]], ignore_index=True)
    idx["y"] = idx["y_asthma_vs_normal"].astype(int)
    return idx, np.stack(list(ki) + list(si))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kauh-store", type=Path, default=PROJECT / "features/kauh_logmel")
    ap.add_argument("--spr-store", type=Path, default=PROJECT / "features/spr_logmel")
    ap.add_argument("--methods", nargs="+", default=METHODS)
    ap.add_argument("--s-repeats", type=int, default=2)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", type=Path, default=PROJECT / "results/exp3")
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    idx, images = load_data(args.kauh_store, args.spr_store)
    y = idx["y"].to_numpy()
    K = np.flatnonzero(idx["domain"] == "KAUH")
    S = np.flatnonzero(idx["domain"] == "SPR")
    summ = idx.groupby(["domain", "y"]).agg(segments=("segment_id", "size"), recordings=("recording_id", "nunique"),
                                             patients=("cluster", "nunique"))
    summ.to_csv(args.out / "data_summary.csv")
    print(summ.to_string(), flush=True)

    cnn = CNNExtractor()
    fc = FeatureCache(idx, images, cnn)
    pred, probe_rows = [], []
    t0 = time.perf_counter()
    for method in args.methods:
        sc = method == "spectrum_correction"
        # ---- KAUH -> SPR (+ dataset probe on the same KAUH-fitted features)
        rows = np.concatenate([K, S])
        F = fc.get(method, rows if sc else K, rows)
        pred += to_rows(idx, S, predict(F, K, S, y), "KtoS", 0, 0, method)
        dom = (idx["domain"].to_numpy()[rows] == "SPR").astype(int)
        grp = idx["cluster"].to_numpy()[rows]
        for name, parts in (FSETS | {"lbp+glcm": ["lbp", "glcm"]}).items():
            X = np.hstack([F[p] for p in parts])
            pr = np.empty(len(X), dtype=int)
            for a, b in StratifiedGroupKFold(5, shuffle=True, random_state=args.seed).split(X, dom, grp):
                pr[b] = make_clf().fit(X[a], dom[a]).predict(X[b])
            probe_rows.append({"method": method, "features": name,
                               "dataset_probe_bacc": balanced_accuracy_score(dom, pr)})
        # ---- SPR -> KAUH
        rows = np.concatenate([S, K])
        F = fc.get(method, rows if sc else S, rows)
        pred += to_rows(idx, K, predict(F, S, K, y), "StoK", 0, 0, method)
        # ---- within-dataset references
        for scen, D, reps in (("K_within", K, 1), ("S_within", S, args.s_repeats)):
            pats = idx.iloc[D].drop_duplicates("cluster")[["cluster", "y"]].reset_index(drop=True)
            cl = idx["cluster"].to_numpy()[D]
            for rep in range(reps):
                cv = StratifiedGroupKFold(5, shuffle=True, random_state=args.seed + rep)
                for fold, (a, b) in enumerate(cv.split(pats, pats["y"], pats["cluster"])):
                    tr = D[np.isin(cl, pats["cluster"][a].to_numpy())]
                    te = D[np.isin(cl, pats["cluster"][b].to_numpy())]
                    rows = np.concatenate([tr, te])
                    F = fc.get(method, rows if sc else tr, rows)
                    pred += to_rows(idx, te, predict(F, tr, te, y), scen, rep, fold, method)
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
