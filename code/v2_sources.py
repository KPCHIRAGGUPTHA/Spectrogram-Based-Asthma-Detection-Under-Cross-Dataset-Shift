"""Where do the Asthma Detection V2 clips come from? Summarise fingerprint matches of every V2 clip against
KAUH, ICBHI 2017 and SPRSound, and compare the V2 class label with the source patient's diagnosis.

Input: results/duplicates_v2_sources.csv (find_duplicates_spectral.py on V2 + ICBHI + SPRSound + KAUH),
results/duplicates_kauh_v2.csv (earlier V2-KAUH run), the four manifests.
Output: results/v2_sources.csv (one row per V2 clip) and results/v2_sources.md (tables).

    python code/v2_sources.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp1_report import md  # noqa: E402

PROJECT = Path(__file__).resolve().parents[1]
ORDER = ["KAUH", "ICBHI", "SPR"]


def main() -> int:
    v2 = pd.read_csv(PROJECT / "data/asthma_v2/manifest.csv")
    v2 = v2[~v2["exclude"]].copy()
    man = pd.concat([pd.read_csv(PROJECT / f) for f in
                     ("data/kauh/manifest.csv", "data/icbhi/manifest.csv", "data/sprsound/manifest.csv")],
                    ignore_index=True)
    info = man.drop_duplicates("recording_id").set_index("recording_id")
    dev_col = np.where(info["dataset"] == "KAUH", "Littmann 3200 (" + info.get("filter_mode", "").astype(str) + ")",
                       np.where(info["dataset"] == "SPR", "Yunting II", info.get("device", "").astype(str)))
    info["src_device"] = dev_col

    d = pd.concat([pd.read_csv(PROJECT / "results" / f) for f in ("duplicates_v2_sources.csv", "duplicates_kauh_v2.csv")])
    d = d[d["match"]]
    a = d[d["dataset_b"] == "V2"][["rec_b", "rec_a", "dataset_a", "ber", "overlap_s"]]
    b = d[d["dataset_a"] == "V2"][["rec_a", "rec_b", "dataset_b", "ber", "overlap_s"]]
    pairs = pd.concat([a.set_axis(["v2", "src", "src_dataset", "ber", "overlap_s"], axis=1),
                       b.set_axis(["v2", "src", "src_dataset", "ber", "overlap_s"], axis=1)])
    pairs = pairs[pairs["src_dataset"] != "V2"]
    pairs["rank"] = pairs["src_dataset"].map({k: i for i, k in enumerate(ORDER)})
    best = pairs.sort_values(["ber", "rank"]).drop_duplicates("v2").set_index("v2")
    n_src = pairs.groupby("v2")["src_dataset"].nunique()

    v2["source"] = v2["recording_id"].map(best["src_dataset"]).fillna("untraced")
    v2["source_recording"] = v2["recording_id"].map(best["src"]).fillna("")
    v2["ber"] = v2["recording_id"].map(best["ber"])
    v2["n_source_datasets"] = v2["recording_id"].map(n_src).fillna(0).astype(int)
    src = v2["source_recording"].where(v2["source_recording"] != "")
    v2["source_patient"] = src.map(info["patient_id"])
    v2["source_diagnosis"] = src.map(info["diagnosis"]).astype(str).str.strip().str.lower().replace("nan", "")
    v2["source_device"] = src.map(info["src_device"])
    v2["source_sr"] = src.map(info["sample_rate"])
    v2["label_agrees"] = np.where(v2["source"] == "untraced", np.nan,
                                  (v2["source_diagnosis"].str.contains("asthma") == (v2["diagnosis"] == "asthma"))
                                  & ((v2["diagnosis"] != "normal") | (v2["source_diagnosis"] == "normal")))
    # Subject-level clusters for V2: the P-numbers are blocks of ~5 clips, and one ICBHI subject can span several
    # blocks. Merge P-groups that share a traced ICBHI subject (union-find); untraced groups stay as they are.
    # KAUH copies are not linked here: they never enter the clean set and get their own clusters in exp2_report.
    parent = {g: g for g in v2["patient_id"]}

    def find(g):
        while parent[g] != g:
            parent[g] = parent[parent[g]]
            g = parent[g]
        return g
    icb = v2[v2["source"] == "ICBHI"]
    for _, grp_ in icb.groupby("source_patient")["patient_id"]:
        gs = sorted(set(grp_))
        for g in gs[1:]:
            parent[find(g)] = find(gs[0])
    v2["cluster"] = v2["patient_id"].map(find)
    cols = ["recording_id", "patient_id", "cluster", "diagnosis", "sample_rate", "duration_s", "source", "source_recording",
            "source_patient", "source_diagnosis", "source_device", "source_sr", "ber", "n_source_datasets", "label_agrees"]
    v2[cols].to_csv(PROJECT / "results/v2_sources.csv", index=False)

    out = ["# Origin of the Asthma Detection V2 clips\n",
           f"{len(v2)} V2 clips after removing byte-identical duplicates. Match = fingerprint BER < 0.30 "
           "(find_duplicates_spectral.py); the lowest-BER source is used.\n"]
    t = v2.pivot_table(index=["diagnosis", "sample_rate"], columns="source", values="recording_id",
                       aggfunc="count", fill_value=0)
    t["total"] = t.sum(axis=1)
    out += ["## V2 class x sample rate by source\n", md(t), ""]
    tr = v2[v2["source"] != "untraced"]
    t2 = tr.groupby(["diagnosis", "source", "source_diagnosis"]).agg(
        clips=("recording_id", "size"), source_patients=("source_patient", "nunique"),
        devices=("source_device", lambda s: ", ".join(sorted(set(map(str, s)))))).reset_index()
    out += ["## Traced clips: V2 label vs diagnosis of the source patient\n", md(t2, index=False), ""]
    cl = v2[v2["diagnosis"].isin(["asthma", "normal"]) & (v2["source"] != "KAUH")].groupby("diagnosis").agg(
        p_groups=("patient_id", "nunique"), clusters=("cluster", "nunique"))
    out += ["## P-groups merged into subject-level clusters (clean asthma / healthy)\n", md(cl), ""]
    out += [f"Clips matched in more than one source dataset: {(v2['n_source_datasets'] > 1).sum()}\n"]
    clean = v2[(v2["diagnosis"].isin(["asthma", "normal"])) & (v2["source"] != "KAUH") & (v2["duration_s"] >= 5)]
    t3 = clean.groupby(["diagnosis", "source", "source_diagnosis"], dropna=False).agg(
        clips=("recording_id", "size"), v2_groups=("patient_id", "nunique"),
        source_patients=("source_patient", "nunique")).reset_index()
    out += ["## Experiment 2 'V2 clean' set (asthma / healthy, >= 5 s, not KAUH copies) by source\n",
            md(t3, index=False), ""]
    (PROJECT / "results/v2_sources.md").write_text("\n".join(out), encoding="utf-8")
    print("\n".join(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
