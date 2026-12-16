"""Build a per-file manifest for the ICBHI 2017 Respiratory Sound Database (Rocha et al., 2019; Kaggle mirror).

Filename: <patient>_<recording index>_<chest location>_<acquisition mode>_<device>.wav,
e.g. 101_1b1_Al_sc_Meditron.wav (sc = single channel, mc = multichannel). Diagnosis per patient comes
from patient_diagnosis.csv (no header: patient, diagnosis). The release has a single asthma patient, so
ICBHI is used here to trace the sources of the Asthma Detection V2 clips, not as a training set.

    python code/icbhi_manifest.py            # searches data/icbhi/extracted
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import wave
from pathlib import Path

import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=PROJECT / "data/icbhi/extracted")
    ap.add_argument("--out", type=Path, default=PROJECT / "data/icbhi/manifest.csv")
    args = ap.parse_args(argv)

    diag_files = list(args.root.rglob("patient_diagnosis.csv"))
    if not diag_files:
        raise SystemExit("patient_diagnosis.csv not found under " + str(args.root))
    diag = pd.read_csv(diag_files[0], header=None, names=["patient", "diagnosis"])
    diag = dict(zip(diag["patient"].astype(int), diag["diagnosis"].str.strip().str.lower()))

    seen, rows = {}, []
    for p in sorted(args.root.rglob("*.wav")):
        parts = p.stem.split("_")
        if len(parts) != 5:
            raise SystemExit(f"unexpected filename {p.name}")
        if p.stem in seen:            # the Kaggle mirror may hold the same file in two folders
            continue
        seen[p.stem] = p
        pat, rec, loc, acq, dev = parts
        with wave.open(str(p)) as w:
            sr, n = w.getframerate(), w.getnframes()
        try:
            rel = p.relative_to(PROJECT).as_posix()
        except ValueError:
            rel = str(p)
        d = diag.get(int(pat), "unknown")
        rows.append({"dataset": "ICBHI", "patient_id": f"ICBHI_{int(pat)}", "recording_id": f"ICBHI_{p.stem}",
                     "diagnosis": "normal" if d == "healthy" else d, "chest_location": loc,
                     "acquisition_mode": acq, "device": dev, "sample_rate": sr, "duration_s": round(n / sr, 3),
                     "md5": hashlib.md5(p.read_bytes()).hexdigest(), "file": rel})
    df = pd.DataFrame(rows)
    df["y_asthma_vs_normal"] = df["diagnosis"].map({"asthma": 1, "normal": 0})
    df["exclude"] = df["md5"].duplicated(keep="first")
    df["exclude_reason"] = ""
    df.loc[df["exclude"], "exclude_reason"] = "byte-identical copy of another file"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"{len(df)} recordings, {df['patient_id'].nunique()} patients -> {args.out}")
    print(df.groupby("diagnosis").agg(recordings=("recording_id", "size"), patients=("patient_id", "nunique"),
                                      devices=("device", lambda s: ",".join(sorted(set(s))))).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
