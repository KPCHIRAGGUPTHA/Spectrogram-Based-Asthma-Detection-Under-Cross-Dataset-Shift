"""Experiment 3 diagnostic: do KAUH-trained asthma models detect wheezes in SPRSound even though they cannot
predict the SPRSound diagnosis?

SPRSound annotates every 2022/2023 recording at record level (Normal, CAS = continuous adventitious sounds,
i.e. wheeze / rhonchi / stridor, DAS, CAS & DAS, Poor Quality). Most SPRSound asthma recordings are annotated
Normal, and some control recordings contain CAS. This script scores the KAUH -> SPRSound predictions against
the CAS annotation instead of the diagnosis: AUC for recordings with CAS (CAS or CAS & DAS) versus recordings
annotated Normal, any diagnosis, with a patient-cluster bootstrap (2000x) and paired differences vs no
harmonization. The within-SPRSound models (trained on diagnosis) are scored the same way for comparison.

    python code/exp3_wheeze_check.py      # -> results/exp3/wheeze_check.csv, wheeze_check.md
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp1_report import METHOD_ORDER, md  # noqa: E402

PROJECT = Path(__file__).resolve().parents[1]
B = 2000


def main() -> int:
    res = PROJECT / "results/exp3"
    p = pd.read_csv(res / "predictions.csv")
    ann = pd.read_csv(PROJECT / "data/sprsound/manifest.csv").set_index("recording_id")["record_annotation"]
    p["ann"] = p["recording_id"].map(ann).fillna("")
    p = p[(p["domain"] == "SPR") & (p["ann"].str.contains("CAS") | (p["ann"] == "Normal"))].copy()
    p["cas"] = p["ann"].str.contains("CAS").astype(int)

    rows = []
    for scen in ("KtoS", "S_within"):
        d0 = p[(p["scenario"] == scen) & (p["repeat"] == 0)]
        pats = sorted(d0["patient_id"].unique())
        pid = {q: i for i, q in enumerate(pats)}
        rng = np.random.default_rng(0)
        W = np.zeros((B, len(pats)))
        np.add.at(W, (np.repeat(np.arange(B), len(pats)), rng.integers(0, len(pats), (B, len(pats))).ravel()), 1)

        def auc(d):
            d = d.sort_values("recording_id")
            y, s, w = d["cas"].to_numpy(), d["prob"].to_numpy(), W[:, d["patient_id"].map(pid).to_numpy()]
            bs = np.array([roc_auc_score(y, s, sample_weight=w[b]) if w[b][y == 1].sum() and w[b][y == 0].sum()
                           else np.nan for b in range(B)])
            return roc_auc_score(y, s), bs

        for f in ("late", "lbp", "glcm", "cnn", "early"):
            got = {m: auc(d0[(d0["features"] == f) & (d0["method"] == m)]) for m in METHOD_ORDER
                   if len(d0[(d0["features"] == f) & (d0["method"] == m)])}
            for m, (pt, bs) in got.items():
                lo, hi = np.nanpercentile(bs, [2.5, 97.5])
                dpt, dbs = pt - got["none"][0], bs - got["none"][1]
                dlo, dhi = np.nanpercentile(dbs, [2.5, 97.5])
                rows.append({"scenario": scen, "features": f, "method": m, "auc_cas": pt, "lo": lo, "hi": hi,
                             "d_vs_none": dpt, "d_lo": dlo, "d_hi": dhi})
    out = pd.DataFrame(rows)
    out.to_csv(res / "wheeze_check.csv", index=False)
    n = p.drop_duplicates("recording_id")
    txt = ["# Experiment 3: KAUH-trained models as wheeze detectors on SPRSound\n",
           f"{len(n)} SPRSound recordings annotated CAS ({int(n['cas'].sum())}) or Normal, "
           f"{n['patient_id'].nunique()} patients. AUC of the asthma score for CAS vs Normal (any diagnosis); "
           "95% patient-cluster bootstrap CI; difference vs no harmonization paired.\n",
           md(out.round(3), index=False)]
    (res / "wheeze_check.md").write_text("\n".join(txt), encoding="utf-8")
    print("\n".join(txt))
    return 0


if __name__ == "__main__":
    sys.exit(main())
