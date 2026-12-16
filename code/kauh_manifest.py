"""Build a per-file manifest for the KAUH lung-sound dataset (Fraiwan et al., Data in Brief 2021).

Each of the 112 patients has ONE recording, exported three times through the Littmann 3200 filter
modes (Bell / Diaphragm / Extended). The three files of a patient are therefore not independent:
every split must be made on `patient_id`, never on `recording_id`.

Filename format (paper 21, Sec. "Data description"):
    <B|D|E>P<id>_<diagnosis>,<sound type>,<chest location>,<age>,<sex>.wav
    e.g. "BP60_heart failure,Crep,P L L,83,F.wav"

Usage:
    python code/kauh_manifest.py                       # defaults to data/kauh/extracted/audio
    python code/kauh_manifest.py --audio-dir PATH --out data/kauh/manifest.csv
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

MODES = {"B": "bell", "D": "diaphragm", "E": "extended"}

# Raw diagnosis (lowercased, whitespace-collapsed) -> normalised diagnosis.
# Paper 21: seven ailments = asthma, heart failure, pneumonia, bronchitis (BRON), pleural effusion,
# lung fibrosis, COPD; plus normal (N). Some patients carry two diagnoses.
DIAGNOSIS_MAP = {
    "n": "normal",
    "asthma": "asthma",
    "copd": "copd",
    "heart failure": "heart_failure",
    "pneumonia": "pneumonia",
    "lung fibrosis": "lung_fibrosis",
    "bron": "bronchitis",
    "plueral effusion": "pleural_effusion",  # typo in the release
    "pleural effusion": "pleural_effusion",
    "asthma and lung fibrosis": "asthma+lung_fibrosis",
    "heart failure + copd": "heart_failure+copd",
    "heart failure + lung fibrosis": "heart_failure+lung_fibrosis",
}

# Sound-type tokens (paper 21): I=inspiratory, E=expiratory, W=wheezes, C=crackles, B=bronchial,
# N=normal, Crep=crepitations, Bronchial=bronchial.
LOCATION_WORDS = {"A": "anterior", "P": "posterior"}

# Defects in the Mendeley v3 release, found by kauh_manifest.py checks + find_shared_audio.py
# (byte-identical files) and confirmed by length and band-energy (20-100 Hz vs 200-500 Hz) profile.
KNOWN_BAD = {
    "KAUH_DP009": "byte-identical to KAUH_BP009; spectral profile is Bell, so the Diaphragm file is a copy",
    "KAUH_EP076": "byte-identical to KAUH_EP077 (asthma patient); length matches P077 not P076; P076 extended missing",
    "KAUH_BP100": "byte-identical to KAUH_BP101 (asthma patient); length matches P101 not EP100",
    "KAUH_DP100": "byte-identical to KAUH_DP101 (asthma patient); length matches P101 not EP100",
}

NAME_RE = re.compile(r"^(?P<mode>[BDE])P(?P<pid>\d+)_(?P<rest>.+)\.wav$", re.IGNORECASE)


def norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def parse_name(name: str) -> dict:
    m = NAME_RE.match(name)
    if not m:
        raise ValueError(f"Unrecognised KAUH filename: {name!r}")
    fields = [norm_text(f) for f in m.group("rest").split(",")]
    if len(fields) != 5:
        raise ValueError(f"Expected 5 comma-separated fields in {name!r}, got {fields}")
    diag_raw, sound_raw, loc_raw, age, sex = fields
    diag_key = diag_raw.lower()
    if diag_key not in DIAGNOSIS_MAP:
        raise ValueError(f"Unknown diagnosis {diag_raw!r} in {name!r}; add it to DIAGNOSIS_MAP")
    pid = int(m.group("pid"))
    loc_tokens = loc_raw.upper().split()
    return {
        "dataset": "KAUH",
        "patient_id": f"KAUH_P{pid:03d}",
        "patient_num": pid,
        "filter_mode": MODES[m.group("mode").upper()],
        "recording_id": f"KAUH_{m.group('mode').upper()}P{pid:03d}",
        "diagnosis_raw": diag_raw,
        "diagnosis": DIAGNOSIS_MAP[diag_key],
        "sound_raw": sound_raw,
        "has_wheeze": "W" in sound_raw.upper().split(),
        "has_crackle": any(t in ("C", "CREP") for t in sound_raw.upper().split()),
        "location_raw": loc_raw,
        "location_surface": LOCATION_WORDS.get(loc_tokens[0], "unknown") if loc_tokens else "unknown",
        "age": int(age),
        "sex": sex.upper(),
    }


def wav_info(path: Path) -> dict:
    with wave.open(str(path)) as w:
        sr, ch, sw, n = w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()
    return {"sample_rate": sr, "channels": ch, "sample_width_bytes": sw, "n_samples": n,
            "duration_s": round(n / sr, 3)}


def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def add_task_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Binary targets. Comorbid asthma (asthma+lung_fibrosis) is excluded (NA) from both tasks."""
    d = df["diagnosis"]
    df["y_asthma_vs_normal"] = pd.Series(pd.NA, index=df.index, dtype="Int8")
    df.loc[d == "asthma", "y_asthma_vs_normal"] = 1
    df.loc[d == "normal", "y_asthma_vs_normal"] = 0
    df["y_asthma_vs_rest"] = pd.Series(pd.NA, index=df.index, dtype="Int8")
    df.loc[d == "asthma", "y_asthma_vs_rest"] = 1
    df.loc[~d.str.contains("asthma"), "y_asthma_vs_rest"] = 0
    return df


def check(df: pd.DataFrame) -> list[str]:
    """Checks run on the rows that are NOT excluded, so only unexplained defects fail."""
    problems = []
    missing = set(KNOWN_BAD) - set(df["recording_id"])
    if missing:
        problems.append(f"KNOWN_BAD entries not found (different release?): {sorted(missing)}")
    df = df[~df["exclude"]]
    per_patient = df.groupby("patient_id")["filter_mode"].nunique()
    if (per_patient != 3).any():
        print(f"Note: patients with fewer than 3 usable modes: {list(per_patient[per_patient != 3].index)}")
    meta_cols = ["diagnosis", "sound_raw", "location_raw", "age", "sex"]
    inconsistent = df.groupby("patient_id")[meta_cols].nunique().gt(1).any(axis=1)
    if inconsistent.any():
        problems.append(f"metadata differs between modes for: {list(inconsistent[inconsistent].index)}")
    lens = df.groupby("patient_id")["n_samples"].nunique()
    if (lens != 1).any():
        problems.append(f"modes differ in length for: {list(lens[lens != 1].index)}")
    if df["md5"].duplicated().any():
        problems.append(f"duplicate audio files: {list(df.loc[df['md5'].duplicated(keep=False), 'file'])}")
    return problems


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--audio-dir", type=Path, default=PROJECT / "data/kauh/extracted/audio")
    ap.add_argument("--out", type=Path, default=PROJECT / "data/kauh/manifest.csv")
    args = ap.parse_args(argv)

    files = sorted(args.audio_dir.glob("*.wav"))
    if not files:
        print(f"No .wav files in {args.audio_dir}", file=sys.stderr)
        return 1

    rows = []
    for p in files:
        row = parse_name(p.name)
        row.update(wav_info(p))
        row["md5"] = md5(p)
        row["file"] = p.relative_to(PROJECT).as_posix() if p.is_relative_to(PROJECT) else str(p)
        rows.append(row)

    df = pd.DataFrame(rows).sort_values(["patient_num", "filter_mode"]).reset_index(drop=True)
    df = add_task_labels(df.drop(columns="patient_num"))
    df["exclude"] = df["recording_id"].isin(KNOWN_BAD)
    df["exclude_reason"] = df["recording_id"].map(KNOWN_BAD).fillna("")

    problems = check(df)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)

    pat = df.drop_duplicates("patient_id")
    print(f"Wrote {len(df)} rows ({pat.shape[0]} patients) -> {args.out}")
    print(f"Excluded {int(df['exclude'].sum())} defective files: {sorted(KNOWN_BAD)}")
    print("Sample rates:", dict(df["sample_rate"].value_counts()),
          f"| duration {df['duration_s'].min()}-{df['duration_s'].max()} s")
    print("\nPatients per diagnosis:")
    print(pat["diagnosis"].value_counts().to_string())
    print("\nasthma_vs_normal:", dict(pat["y_asthma_vs_normal"].value_counts()),
          "| asthma_vs_rest:", dict(pat["y_asthma_vs_rest"].value_counts()))
    if problems:
        print("\nCHECKS FAILED:\n  " + "\n  ".join(problems), file=sys.stderr)
        return 2
    print("\nChecks passed on non-excluded files: metadata and length agree across modes; no duplicate files.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
