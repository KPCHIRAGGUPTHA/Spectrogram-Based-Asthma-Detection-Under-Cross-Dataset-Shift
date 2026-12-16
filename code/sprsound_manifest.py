"""Build a per-file manifest for SPRSound (SJTU Paediatric Respiratory Sound Database; Zhang et al., IEEE TBioCAS
2022; BioCAS 2022-2025 challenge releases, CC BY 4.0), with patient-level diagnoses.

Recordings: Yunting model II stethoscope, Shanghai Children's Medical Center, children aged 1 month - 18 years.
Filename: <patient>_<age>_<gender 0=M/1=F>_<location p1-p8>_<recording number>.wav, JSON annotation alongside.
Diagnoses come from the release's "Patient Summary" CSVs, matched to the release year of the recording:
  BioCAS2022 (train + test)  -> SPRSound_patient_summary.csv
  BioCAS2023                 -> Grand_Challenge'23_patient_summary.csv
  BioCAS2024                 -> Grand_Challenge'24_patient_summary.csv
  BioCAS2025                 -> no summary (and partly anonymised IDs): not used
A patient listed with different diagnoses in different summaries gets no label (conflict). Recordings
annotated "Poor Quality" at record level (2022/2023 JSON) and byte-identical copies are excluded.
Labels: asthma = "Asthma"; normal = "Control group".

    python -I code/sprsound_manifest.py      # -> data/sprsound/manifest.csv
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import wave
from pathlib import Path

import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
SUMMARY = {"BioCAS2022": "SPRSound_patient_summary.csv", "BioCAS2023": "Grand_Challenge'23_patient_summary.csv",
           "BioCAS2024": "Grand_Challenge'24_patient_summary.csv"}


def norm_dx(s: str) -> str:
    s = str(s).strip().lower()
    return {"control group": "normal", "asthma": "asthma"}.get(s, s)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=PROJECT / "data/sprsound/raw")
    ap.add_argument("--out", type=Path, default=PROJECT / "data/sprsound/manifest.csv")
    args = ap.parse_args(argv)

    dx_by_year, all_dx = {}, {}
    for year, fn in SUMMARY.items():
        d = pd.read_csv(args.root / "Patient Summary" / fn, dtype=str)
        m = dict(zip(d["patient_num"].str.strip(), d["disease"].map(norm_dx)))
        dx_by_year[year] = m
        for p, dx in m.items():
            all_dx.setdefault(p, set()).add(dx)
    conflict = {p for p, s in all_dx.items() if len(s) > 1}

    jsons = {p.stem: p for p in args.root.rglob("*.json")}
    rows = []
    for year in SUMMARY:
        for p in sorted((args.root / year).rglob("*.wav")):
            parts = p.stem.split("_")
            if len(parts) != 5 or not parts[0]:
                continue
            pat, age, sex, loc, recno = parts
            rec_ann = ""
            j = jsons.get(p.stem)
            if j is not None:
                try:
                    rec_ann = str(json.loads(j.read_text(encoding="utf-8")).get("record_annotation", "")).strip()
                except (ValueError, UnicodeDecodeError):
                    rec_ann = "unreadable"
            with wave.open(str(p)) as w:
                sr, n = w.getframerate(), w.getnframes()
            dx = dx_by_year[year].get(pat, "unknown")
            rows.append({"dataset": "SPR", "patient_id": f"SPR_{pat}", "recording_id": f"SPR_{year[-4:]}_{p.stem}",
                         "release": year, "split_dir": p.parent.name, "diagnosis": dx,
                         "dx_conflict": pat in conflict, "age": float(age), "sex": "F" if sex == "1" else "M",
                         "chest_location": loc, "record_annotation": rec_ann, "sample_rate": sr,
                         "duration_s": round(n / sr, 3), "md5": hashlib.md5(p.read_bytes()).hexdigest(),
                         "file": p.relative_to(PROJECT).as_posix()})
    df = pd.DataFrame(rows)
    lab = df["diagnosis"].map({"asthma": 1, "normal": 0})
    lab[df["dx_conflict"]] = float("nan")
    df["y_asthma_vs_normal"] = lab
    df["exclude"] = False
    df["exclude_reason"] = ""
    for mask, why in ((df["record_annotation"].str.lower() == "poor quality", "poor quality (record annotation)"),
                      (df["md5"].duplicated(keep="first"), "byte-identical copy of another file")):
        new = mask & ~df["exclude"]
        df.loc[new, "exclude"] = True
        df.loc[new, "exclude_reason"] = why
    if df["recording_id"].duplicated().any():
        raise SystemExit("recording_id not unique")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)

    print(f"{len(df)} recordings, {df['patient_id'].nunique()} patients, {len(conflict)} patients with conflicting "
          f"diagnoses -> {args.out}")
    print("sample rates:", df["sample_rate"].value_counts().to_dict())
    print("excluded:", df.loc[df["exclude"], "exclude_reason"].value_counts().to_dict())
    k = df[~df["exclude"] & df["y_asthma_vs_normal"].notna()]
    print(k.groupby("diagnosis").agg(recordings=("recording_id", "size"), patients=("patient_id", "nunique"),
                                     median_s=("duration_s", "median"), min_s=("duration_s", "min"),
                                     age_median=("age", "median")).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
