#!/usr/bin/env python3
"""Extract audio features from the cante100 recordings.

    python flamenco.py              # one row per recording -> cante100_features_v3.csv
    python flamenco.py --windowed   # one row per 30 s window -> cante100_features_windowed.csv
    python flamenco.py --pilot      # windowed extraction on 3 recordings, nothing saved

The audio folder is taken from --audio-dir, or from the environment variable
CANTE100_AUDIO, or defaults to cante100audio/ inside the repository. The
output goes to the repository root unless --out is given.
"""

import argparse
import collections
import os
import warnings
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
from scipy.stats import entropy
from tqdm import tqdm

from palo_templates import PALO_TEMPLATES

REPO_ROOT = Path(__file__).resolve().parent
AUDIO_DIR = Path(os.environ.get("CANTE100_AUDIO", REPO_ROOT / "cante100audio"))
OUTPUT_CSV = REPO_ROOT / "cante100_features_v3.csv"
OUTPUT_WINDOWED = REPO_ROOT / "cante100_features_windowed.csv"
SR = 22050
HOP = 512
N_FFT = 2048
N_MFCC = 13

WINDOW_SEC = 30.0
HOP_SEC = 15.0

# Last element of the file name -> label. Also the list of known labels;
# several entries correct spelling slips in the cante100 file names.
LABEL_MAP = {
    "soleares":             "soleares",
    "seguiriyas":           "seguiriyas",
    "bulerias":             "bulerias",
    "buleria":              "bulerias",
    "buerias":              "bulerias",
    "alegrias":             "alegrias",
    "tientostangos":        "tientostangos",
    "fandangos":            "fandangos",
    "cantesmineros":        "cantesmineros",
    "cantesamericanos":     "cantesamericanos",
    "tonas":                "tonas",
    "malaguenasgraninas":   "malaguenasgraninas",
    "malagenasgranainas":   "malaguenasgraninas",
    "malaguenasgranainas":  "malaguenasgraninas",
    "antoniomairenatonas":  "tonas",
}

TARGET_4 = {"soleares", "seguiriyas", "bulerias", "alegrias"}
PITCH_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

# Same template for every recording: at prediction time the palo is unknown,
# so choosing the template from the label would leak the label into the
# features.
EXTRACTION_TEMPLATE = PALO_TEMPLATES["soleares"]


def parse_label(filename):
    """Palo from the file name: 046_ManuelSotoSordera_Alegrias.mp3 -> alegrias."""
    stem = os.path.splitext(os.path.basename(filename))[0]
    raw = stem.split("_")[-1].lower()
    return LABEL_MAP.get(raw, raw)


def list_audio(audio_dir):
    return sorted(str(p) for p in Path(audio_dir).iterdir() if p.suffix.lower() == ".mp3")


def extract_positional_features(degrees, palo_template, offset_beats=-2):
    """Harmonic degree at given positions of the 12-pulse cycle.

    `degrees` holds the chroma degree (0-11, relative to the tonic) at each
    detected beat. Beat i is placed at position ((i - offset_beats) mod 12) + 1,
    counted from librosa's first beat. That beat is not aligned with the
    compás, so the positions are arbitrary up to a rotation (see README).
    Position 10 is the resolution and position 3 the tension beat of the
    soleares template.
    """
    cycle_length = palo_template["cycle_length"]
    accents = palo_template["accents"]

    pos_degrees = collections.defaultdict(list)
    for i, deg in enumerate(degrees):
        position = ((i - offset_beats) % cycle_length) + 1
        pos_degrees[position].append(deg)

    pos10 = pos_degrees.get(10, [])
    freq_tonica_pos10 = pos10.count(0) / len(pos10) if pos10 else 0.0

    pos3 = pos_degrees.get(3, [])
    freq_bII_pos3 = pos3.count(1) / len(pos3) if pos3 else 0.0

    entropies = []
    for pos in accents:
        degs = pos_degrees.get(pos, [])
        if len(degs) > 1:
            counts = np.bincount(degs, minlength=12)
            entropies.append(float(entropy(counts + 1e-9)))
    harmonic_entropy_mean = np.mean(entropies) if entropies else 0.0

    return {
        "freq_tonica_pos10":     round(freq_tonica_pos10, 3),
        "freq_bII_pos3":         round(freq_bII_pos3, 3),
        "harmonic_entropy_mean": round(harmonic_entropy_mean, 3),
    }


def _detect_tonica(y, sr):
    """Pitch class with the highest mean chroma over the signal, used as the tonic."""
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=HOP)
    return int(np.argmax(chroma.mean(axis=1)))


def _extract_from_signal(y, sr, tonica, palo_template=EXTRACTION_TEMPLATE):
    """All features of one signal, given its tonic (detected beforehand)."""
    # Chroma profile relative to the tonic, normalised to sum 1.
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=HOP)
    chroma_rel = np.roll(chroma.mean(axis=1), -tonica)
    chroma_rel = chroma_rel / (chroma_rel.sum() + 1e-8)

    # Named copies of chroma_rel_1 and chroma_rel_10, kept for readability.
    bII_energy = float(chroma_rel[1])
    bVII_energy = float(chroma_rel[10])

    f0, voiced_flag, _ = librosa.pyin(
        y, sr=sr,
        fmin=librosa.note_to_hz("C2"),
        fmax=librosa.note_to_hz("C6"),
        hop_length=HOP,
    )
    voiced_f0 = f0[voiced_flag & ~np.isnan(f0)]
    pct_voiced = float(np.mean(voiced_flag))
    if len(voiced_f0) > 0:
        f0_median = float(np.median(voiced_f0))
        f0_range = float(voiced_f0.max() - voiced_f0.min())
        f0_std = float(voiced_f0.std())
    else:
        f0_median = f0_range = f0_std = float("nan")

    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC, n_fft=N_FFT, hop_length=HOP)
    mfcc_m = mfcc.mean(axis=1)
    mfcc_s = mfcc.std(axis=1)

    centroid = librosa.feature.spectral_centroid(y=y, sr=sr, n_fft=N_FFT, hop_length=HOP)[0]
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr, n_fft=N_FFT, hop_length=HOP)[0]
    zcr = librosa.feature.zero_crossing_rate(y, hop_length=HOP)[0]
    rms = librosa.feature.rms(y=y, hop_length=HOP)[0]

    tempo_arr, beat_frames = librosa.beat.beat_track(y=y, sr=sr, hop_length=HOP)
    tempo = float(np.atleast_1d(tempo_arr)[0])

    valid_frames = beat_frames[beat_frames < chroma.shape[1]]
    degrees = [int((np.argmax(chroma[:, cf]) - tonica) % 12) for cf in valid_frames]
    pos_feats = extract_positional_features(degrees, palo_template, offset_beats=-2)

    row = {
        "tonica":             tonica,
        "tonica_name":        PITCH_NAMES[tonica],
        "bII_energy":         bII_energy,
        "bVII_energy":        bVII_energy,
        "f0_median_hz":       f0_median,
        "f0_range_hz":        f0_range,
        "f0_std_hz":          f0_std,
        "pct_voiced":         pct_voiced,
        "spec_centroid_mean": float(centroid.mean()),
        "spec_centroid_std":  float(centroid.std()),
        "spec_rolloff_mean":  float(rolloff.mean()),
        "zcr_mean":           float(zcr.mean()),
        "rms_mean":           float(rms.mean()),
        "rms_std":            float(rms.std()),
        "tempo_bpm":          tempo,
        **pos_feats,
    }
    for i, v in enumerate(chroma_rel):
        row[f"chroma_rel_{i}"] = float(v)
    # Major third over minor third, relative to the tonic.
    bIII = float(chroma_rel[3])
    row["ratio_mayor_menor"] = float(chroma_rel[4] / bIII) if bIII != 0.0 else float("nan")
    for i in range(N_MFCC):
        row[f"mfcc_{i + 1}_mean"] = float(mfcc_m[i])
        row[f"mfcc_{i + 1}_std"] = float(mfcc_s[i])

    return row


def extract_features(path, palo_template=EXTRACTION_TEMPLATE):
    """Features of a whole recording."""
    y, sr = librosa.load(path, sr=SR, mono=True)
    tonica = _detect_tonica(y, sr)
    return _extract_from_signal(y, sr, tonica, palo_template)


def extract_windowed_features(path, window_sec=WINDOW_SEC, hop_sec=HOP_SEC,
                              palo_template=EXTRACTION_TEMPLATE):
    """Features of windows of `window_sec` seconds, starting every `hop_sec` seconds.

    The tonic is detected once on the whole recording and used for every
    window. A last window shorter than `window_sec` is dropped, so a recording
    shorter than `window_sec` gives no windows.
    """
    y, sr = librosa.load(path, sr=SR, mono=True)
    tonica = _detect_tonica(y, sr)

    window_samples = int(window_sec * sr)
    hop_samples = int(hop_sec * sr)

    windows = []
    start = 0
    while start + window_samples <= len(y):
        feats = _extract_from_signal(y[start:start + window_samples], sr, tonica, palo_template)
        feats["window_idx"] = len(windows)
        feats["start_sec"] = round(start / sr, 3)
        windows.append(feats)
        start += hop_samples
    return windows


def main(audio_dir=AUDIO_DIR, out=OUTPUT_CSV):
    mp3s = list_audio(audio_dir)
    print(f"Files found: {len(mp3s)}")

    rows, errors = [], []
    for path in tqdm(mp3s, desc="Extracting features", unit="track"):
        fname = os.path.basename(path)
        label = parse_label(fname)
        try:
            feats = extract_features(path)
            feats["filename"] = fname
            feats["label"] = label
            feats["label_4class"] = label if label in TARGET_4 else "other"
            rows.append(feats)
        except Exception as exc:
            errors.append(fname)
            tqdm.write(f"  ERROR {fname}: {exc}")
    if not rows:
        raise SystemExit("No recording could be processed.")

    df = pd.DataFrame(rows)
    meta = ["filename", "label", "label_4class"]
    df = df[meta + [c for c in df.columns if c not in meta]]
    df.to_csv(out, index=False)

    print(f"\nSaved {out} ({df.shape[0]} rows, {df.shape[1]} columns)")
    if errors:
        print(f"Errors ({len(errors)}): {errors}")
    print("\nRecordings per palo:")
    print(df["label"].value_counts().to_string())
    return df


def main_windowed(audio_dir=AUDIO_DIR, out=OUTPUT_WINDOWED, window_sec=WINDOW_SEC,
                  hop_sec=HOP_SEC, pilot=False, n_pilot=3):
    targets = []
    for p in list_audio(audio_dir):
        label = parse_label(p)
        if label in TARGET_4:
            targets.append((p, label))
    if pilot:
        targets = targets[:n_pilot]
    print(f"{'Pilot: ' if pilot else ''}{len(targets)} recordings, "
          f"window {window_sec:g} s, hop {hop_sec:g} s")

    rows, errors = [], []
    for path, label in tqdm(targets, desc="Extracting windows", unit="track"):
        fname = os.path.basename(path)
        try:
            windows = extract_windowed_features(path, window_sec, hop_sec)
        except Exception as exc:
            errors.append(fname)
            tqdm.write(f"  ERROR {fname}: {exc}")
            continue
        if not windows:
            errors.append(fname)
            tqdm.write(f"  {fname}: shorter than {window_sec:g} s, no windows")
        for w in windows:
            w["track_id"] = os.path.splitext(fname)[0]
            w["filename"] = fname
            w["label"] = label
            w["label_4class"] = label  # same columns as the per-recording file
            rows.append(w)
    if not rows:
        raise SystemExit("No window could be extracted.")

    df = pd.DataFrame(rows)
    meta = ["track_id", "window_idx", "start_sec", "filename", "label", "label_4class"]
    feat_cols = [c for c in df.columns if c not in meta]
    df = df[meta + feat_cols]

    if pilot:
        _pilot_report(df, feat_cols)
        return df

    df.to_csv(out, index=False)
    print(f"\nSaved {out} ({df.shape[0]} rows, {df.shape[1]} columns)")
    print(f"Recordings: {df.track_id.nunique()}, windows: {len(df)}")
    print("\nWindows per palo:")
    print(df.groupby("label").size().to_string())
    if errors:
        print(f"\nNot processed ({len(errors)}): {errors}")
    return df


def _pilot_report(df, feat_cols):
    print(f"\nPilot: {df.track_id.nunique()} recordings, {len(df)} windows")
    print(df.groupby(["track_id", "label"])["window_idx"].count().rename("windows").to_string())

    nan_counts = df[feat_cols].isna().sum()
    nan_counts = nan_counts[nan_counts > 0]
    print("\nMissing values per column:")
    print(nan_counts.to_string() if len(nan_counts) else "  none")

    if not OUTPUT_CSV.exists():
        print(f"\n{OUTPUT_CSV.name} not found; no comparison with whole-recording features")
        return
    whole = pd.read_csv(OUTPUT_CSV)
    key_feats = ["bII_energy", "bVII_energy", "tempo_bpm", "pct_voiced",
                 "spec_centroid_mean", "f0_median_hz"]
    print("\nMean over windows against the whole recording:")
    print(f"  {'recording':<45} {'feature':<20} {'whole':>9} {'windows':>9} {'diff %':>7}")
    for tid, wins in df.groupby("track_id"):
        ref = whole[whole.filename == tid + ".mp3"]
        if ref.empty:
            print(f"  {tid}: not in {OUTPUT_CSV.name}")
            continue
        for feat in key_feats:
            v_whole = float(ref[feat].iloc[0])
            v_win = float(wins[feat].mean())
            diff = (v_win - v_whole) / (abs(v_whole) + 1e-9) * 100
            print(f"  {tid:<45} {feat:<20} {v_whole:>9.3f} {v_win:>9.3f} {diff:>+7.1f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract audio features from cante100.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--windowed", action="store_true", help="one row per window")
    mode.add_argument("--pilot", action="store_true",
                      help="windowed extraction on 3 recordings, nothing saved")
    parser.add_argument("--audio-dir", type=Path, default=AUDIO_DIR)
    parser.add_argument("--out", type=Path, help="output CSV")
    args = parser.parse_args()

    # librosa and audioread warn on every MP3 decoded; the output is unaffected.
    warnings.filterwarnings("ignore", category=UserWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)
    if args.windowed or args.pilot:
        main_windowed(args.audio_dir, args.out or OUTPUT_WINDOWED, pilot=args.pilot)
    else:
        main(args.audio_dir, args.out or OUTPUT_CSV)
