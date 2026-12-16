"""Build a per-file manifest for the Asthma Detection Dataset Version 2 (Tawfik et al., Kaggle 2024).

Layout: <class folder>/<file>.wav with class folders asthma, Bronchial, copd, healthy, pneumonia.
Filenames start with P<n> (e.g. P10AsthmaIE_49.wav, P10Healthy10S.wav). The release does not document
what P<n> means; consecutive groups of ~5 clips share it, so it is used as the grouping unit
(`patient_id` = V2_<class>_P<n>, conservative: clips of one group never go to both sides of a split).

The release mixes sources (its description: ~170 clips from the KAUH-based "Respiratory Sound Database"
of Fraiwan et al., 212 from ICBHI, the rest from 22 own patients) and sample rates (4 kHz and 44.1 kHz).
Cross-dataset copies are found separately with find_duplicates_spectral.py; exact duplicate files
inside V2 (same md5) are flagged here and all but the first are excluded.

    python code/v2_manifest.py            # -> data/asthma_v2/manifest.csv
"""

from __future__ import annotations

import argparse
import hashlib
import re
import sys
import wave
from pathlib import Path

import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
DEFAULT_DIR = PROJECT / "data/asthma_v2/extracted/Asthma Detection Dataset Version 2/Asthma Detection Dataset Version 2"
CLASS_MAP = {"asthma": "asthma", "bronchial": "bronchitis", "copd": "copd", "healthy": "normal",
             "pneumonia": "pneumonia"}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--audio-dir", type=Path, default=DEFAULT_DIR)
    ap.add_argument("--out", type=Path, default=PROJECT / "data/asthma_v2/manifest.csv")
    ap.add_argument("--kauh-dups", type=Path, default=PROJECT / "results/duplicates_kauh_v2.csv")
    ap.add_argument("--icbhi-dups", type=Path, default=PROJECT / "results/duplicates_icbhi_v2.csv")
    args = ap.parse_args(argv)

    rows = []
    for p in sorted(args.audio_dir.rglob("*.wav")):
        cls = CLASS_MAP[p.parent.name.lower()]
        m = re.match(r"P(\d+)", p.stem)
        if not m:
            raise SystemExit(f"unexpected filename {p.name}")
        with wave.open(str(p)) as w:
            sr, n = w.getframerate(), w.getnframes()
        try:
            rel = p.relative_to(PROJECT).as_posix()
        except ValueError:
            rel = str(p)
        rows.append({
            "dataset": "V2",
            "patient_id": f"V2_{p.parent.name.lower()}_P{int(m.group(1)):02d}",
            "recording_id": f"V2_{p.parent.name.lower()}_{p.stem}",
            "diagnosis": cls,
            "sample_rate": sr,
            "duration_s": round(n / sr, 3),
            "md5": hashlib.md5(p.read_bytes()).hexdigest(),
            "file": rel,
        })
    df = pd.DataFrame(rows)
    df["y_asthma_vs_normal"] = df["diagnosis"].map({"asthma": 1, "normal": 0})
    df["y_asthma_vs_rest"] = (df["diagnosis"] == "asthma").astype(int)
    dup = df["md5"].duplicated(keep="first")
    df["exclude"] = dup
    df["exclude_reason"] = ""
    first = df.drop_duplicates("md5").set_index("md5")["recording_id"]
    df.loc[dup, "exclude_reason"] = "byte-identical copy of " + df.loc[dup, "md5"].map(first)
    if df["recording_id"].duplicated().any():
        raise SystemExit("recording_id not unique")

    # Cross-dataset copies (find_duplicates_spectral.py output), kept as columns: not excluded here,
    # because which copies must go depends on the experiment (they leak only if KAUH is on the other side).
    for col in ("kauh_copy_of", "icbhi_copy_of"):
        df[col] = ""
    for dup_csv, other, col in ((args.kauh_dups, "KAUH", "kauh_copy_of"), (args.icbhi_dups, "ICBHI", "icbhi_copy_of")):
        if dup_csv and dup_csv.exists():
            d = pd.read_csv(dup_csv)
            d = d[d["match"]]
            a = d[(d["dataset_a"] == other) & (d["dataset_b"] == "V2")][["rec_b", "rec_a", "ber"]]
            b = d[(d["dataset_b"] == other) & (d["dataset_a"] == "V2")][["rec_a", "rec_b", "ber"]]
            pairs = pd.concat([a.set_axis(["v2", "src", "ber"], axis=1), b.set_axis(["v2", "src", "ber"], axis=1)])
            best = pairs.sort_values("ber").drop_duplicates("v2").set_index("v2")["src"]
            df[col] = df["recording_id"].map(best).fillna("")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)

    print(f"{len(df)} files, {dup.sum()} exact duplicates excluded -> {args.out}")
    print(df[~df.exclude].groupby(["diagnosis", "sample_rate"]).agg(
        files=("recording_id", "size"), groups=("patient_id", "nunique"),
        kauh_copies=("kauh_copy_of", lambda s: (s != "").sum()),
        icbhi_copies=("icbhi_copy_of", lambda s: (s != "").sum())).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
