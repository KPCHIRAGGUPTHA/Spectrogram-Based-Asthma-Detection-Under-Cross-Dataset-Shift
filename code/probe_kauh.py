"""Preliminary KAUH evaluation of harmonization x feature set, on features from features.py.

For every harmonization method and feature set (lbp, glcm, cnn, and fusions):
  mode_probe_acc   how well the filter mode (bell / diaphragm / extended) can be predicted from the
                   features, 5-fold patient-grouped CV, all modes. Chance = 0.333. LOWER = less device info.
  asthma_<mode>    asthma vs normal, trained on --train-mode recordings, tested on another mode, with
                   5-fold patient-disjoint CV (test patients never seen in training, in any mode).
                   Patient-level balanced accuracy (segment probabilities averaged per recording).
  asthma_same      same, but tested on the training mode (within-mode reference).

PRELIMINARY: harmonizers in the feature store were fitted on all --train-mode images, including those
of test patients (no labels used). The final protocol must refit the harmonizer inside each fold.

    python code/probe_kauh.py features/kauh_logmel/feat_fit-bell --train-mode bell
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PROJECT = Path(__file__).resolve().parents[1]
FEATURE_SETS = {"lbp": ["lbp"], "glcm": ["glcm"], "cnn": ["cnn"], "lbp+glcm": ["lbp", "glcm"],
                "lbp+glcm+cnn": ["lbp", "glcm", "cnn"]}


def clf():
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000, class_weight="balanced"))


def recording_bacc(meta: pd.DataFrame, prob: np.ndarray) -> float:
    r = meta.assign(p=prob).groupby("recording_id").agg(p=("p", "mean"), y=("y", "first"))
    return balanced_accuracy_score(r["y"], (r["p"] >= 0.5).astype(int))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("feat_dir", type=Path)
    ap.add_argument("--index", type=Path, default=PROJECT / "features/kauh_logmel/index.csv")
    ap.add_argument("--train-mode", default="bell")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)

    idx = pd.read_csv(args.index).set_index("segment_id")
    modes = sorted(idx["filter_mode"].unique())
    rows = []
    for npz in sorted(args.feat_dir.glob("*.npz")):
        z = np.load(npz, allow_pickle=True)
        meta = idx.loc[z["segment_id"]].reset_index()
        for fs_name, parts in FEATURE_SETS.items():
            if not all(p in z for p in parts):
                continue
            X = np.hstack([z[p] for p in parts])
            res = {"method": npz.stem, "features": fs_name, "dims": X.shape[1]}

            # 1. device (filter-mode) probe, patients grouped
            y_mode = meta["filter_mode"].to_numpy()
            pred = np.empty(len(meta), dtype=object)
            cv = StratifiedGroupKFold(5, shuffle=True, random_state=args.seed)
            for tr, te in cv.split(X, y_mode, meta["patient_id"]):
                pred[te] = clf().fit(X[tr], y_mode[tr]).predict(X[te])
            res["mode_probe_acc"] = float((pred == y_mode).mean())

            # 2. asthma vs normal, train on one mode, test on every mode, patient-disjoint folds
            task = meta["y_asthma_vs_normal"].notna().to_numpy()
            m = meta[task].assign(y=lambda d: d["y_asthma_vs_normal"].astype(int)).reset_index(drop=True)
            Xt = X[task]
            pats = m.drop_duplicates("patient_id")
            probs = {mode: np.full(len(m), np.nan) for mode in modes}
            cvp = StratifiedGroupKFold(5, shuffle=True, random_state=args.seed)
            for tr_p, te_p in cvp.split(pats, pats["y"], pats["patient_id"]):
                tr_ids, te_ids = set(pats["patient_id"].iloc[tr_p]), set(pats["patient_id"].iloc[te_p])
                tr = (m["patient_id"].isin(tr_ids) & (m["filter_mode"] == args.train_mode)).to_numpy()
                model = clf().fit(Xt[tr], m["y"][tr])
                for mode in modes:
                    te = (m["patient_id"].isin(te_ids) & (m["filter_mode"] == mode)).to_numpy()
                    probs[mode][te] = model.predict_proba(Xt[te])[:, 1]
            for mode in modes:
                sel = m["filter_mode"] == mode
                key = "asthma_same" if mode == args.train_mode else f"asthma_{mode}"
                res[key] = recording_bacc(m[sel], probs[mode][sel.to_numpy()])
            rows.append(res)
            print(f"{res['method']:20s} {fs_name:13s} mode_probe {res['mode_probe_acc']:.3f}  "
                  + "  ".join(f"{k} {v:.3f}" for k, v in res.items() if k.startswith("asthma")), flush=True)

    out = pd.DataFrame(rows)
    shift_cols = [c for c in out if c.startswith("asthma_") and c != "asthma_same"]
    out["asthma_cross_mean"] = out[shift_cols].mean(axis=1)
    out["drop_same_to_cross"] = out["asthma_same"] - out["asthma_cross_mean"]
    if args.out:
        out.to_csv(args.out, index=False)
    print("\n" + out.round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
