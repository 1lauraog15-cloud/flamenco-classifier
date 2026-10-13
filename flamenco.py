#!/usr/bin/env python3
"""
Extrae features de audio musicológicamente informadas del dataset cante100.

  python flamenco.py              → extracción por track (cante100_features_v3.csv)
  python flamenco.py --windowed   → extracción por ventanas (cante100_features_windowed.csv)
  python flamenco.py --pilot      → prueba con 3 tracks, sin guardar CSV
"""

import os
import sys
import warnings
warnings.filterwarnings("ignore")

import collections
import numpy as np
import pandas as pd
import librosa
from scipy.stats import entropy
from tqdm import tqdm

from palo_templates import PALO_TEMPLATES

# ── Config ──────────────────────────────────────────────────────────────────
AUDIO_DIR        = os.path.expanduser("~/Desktop/cante100audio")
OUTPUT_CSV       = os.path.expanduser("~/Desktop/cante100_features_v3.csv")
OUTPUT_WINDOWED  = os.path.expanduser("~/Desktop/cante100_features_windowed.csv")
SR               = 22050
HOP              = 512
N_FFT            = 2048
N_MFCC           = 13

WINDOW_SEC       = 30.0
HOP_SEC          = 15.0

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

TARGET_4     = {"soleares", "seguiriyas", "bulerias", "alegrias"}
PITCH_NAMES  = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

LABEL_TO_TEMPLATE = {
    "soleares":   "soleá",
    "seguiriyas": "seguiriya",
    "bulerias":   "bulería",
    "alegrias":   "alegrías",
}
FALLBACK_TEMPLATE = "soleá"


def parse_label(filename):
    """Extrae palo del nombre: 027_ManuelSotoSordero_Soleares.mp3 → soleares."""
    stem = os.path.splitext(os.path.basename(filename))[0]
    raw  = stem.split("_")[-1].lower()
    return LABEL_MAP.get(raw, raw)


def extract_positional_features(degrees, palo_template, offset_beats=-2):
    """Features posicionales del ciclo de 12 pulsos."""
    cycle_length = palo_template['cycle_length']
    accents      = palo_template['accents']

    pos_degrees = collections.defaultdict(list)
    for i, deg in enumerate(degrees):
        pos_en_ciclo = ((i - offset_beats) % cycle_length) + 1
        pos_degrees[pos_en_ciclo].append(deg)

    pos10             = pos_degrees.get(10, [])
    freq_tonica_pos10 = pos10.count(0) / len(pos10) if pos10 else 0.0

    pos3          = pos_degrees.get(3, [])
    freq_bII_pos3 = pos3.count(1) / len(pos3) if pos3 else 0.0

    entropies = []
    for pos in accents:
        degs = pos_degrees.get(pos, [])
        if len(degs) > 1:
            counts = np.bincount(degs, minlength=12)
            entropies.append(float(entropy(counts + 1e-9)))
    harmonic_entropy_mean = np.mean(entropies) if entropies else 0.0

    return {
        'freq_tonica_pos10':     round(freq_tonica_pos10, 3),
        'freq_bII_pos3':         round(freq_bII_pos3, 3),
        'harmonic_entropy_mean': round(harmonic_entropy_mean, 3),
    }


# ── Core helpers ─────────────────────────────────────────────────────────────

def _detect_tonica(y: np.ndarray, sr: int) -> int:
    """Detecta la clase de pitch de la tónica sobre el audio completo."""
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=HOP)
    return int(np.argmax(chroma.mean(axis=1)))


def _extract_from_signal(
    y: np.ndarray,
    sr: int,
    tonica: int,
    palo_template: dict | None = None,
) -> dict:
    """
    Extrae las 47 features sobre una señal de audio ya cargada.
    Recibe la tónica pre-detectada; no la recomputa.
    """
    # ── Chroma CQT → perfil relativo a tónica ───────────────────────────────
    chroma      = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=HOP)
    chroma_mean = chroma.mean(axis=1)
    chroma_rel  = np.roll(chroma_mean, -tonica)
    chroma_rel  = chroma_rel / (chroma_rel.sum() + 1e-8)

    bII_energy  = float(chroma_rel[1])
    bVII_energy = float(chroma_rel[10])

    # ── pyin F0 ──────────────────────────────────────────────────────────────
    f0, voiced_flag, _ = librosa.pyin(
        y, sr=sr,
        fmin=librosa.note_to_hz("C2"),
        fmax=librosa.note_to_hz("C6"),
        hop_length=HOP,
    )
    voiced_f0  = f0[voiced_flag & ~np.isnan(f0)]
    pct_voiced = float(np.mean(voiced_flag))

    if len(voiced_f0) > 0:
        f0_median = float(np.median(voiced_f0))
        f0_range  = float(voiced_f0.max() - voiced_f0.min())
        f0_std    = float(voiced_f0.std())
    else:
        f0_median = f0_range = f0_std = float("nan")

    # ── MFCCs ────────────────────────────────────────────────────────────────
    mfcc   = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC, n_fft=N_FFT, hop_length=HOP)
    mfcc_m = mfcc.mean(axis=1)
    mfcc_s = mfcc.std(axis=1)

    # ── Spectral ─────────────────────────────────────────────────────────────
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr, n_fft=N_FFT, hop_length=HOP)[0]
    rolloff  = librosa.feature.spectral_rolloff(y=y, sr=sr, n_fft=N_FFT, hop_length=HOP)[0]
    zcr      = librosa.feature.zero_crossing_rate(y, hop_length=HOP)[0]
    rms      = librosa.feature.rms(y=y, hop_length=HOP)[0]

    # ── Tempo + beat ─────────────────────────────────────────────────────────
    tempo_arr, beat_frames = librosa.beat.beat_track(y=y, sr=sr, hop_length=HOP)
    tempo = float(np.atleast_1d(tempo_arr)[0])

    # ── Positional features ───────────────────────────────────────────────────
    if palo_template is not None:
        valid_frames = beat_frames[beat_frames < chroma.shape[1]]
        degrees = [
            int((np.argmax(chroma[:, cf]) - tonica) % 12)
            for cf in valid_frames
        ]
        pos_feats = extract_positional_features(degrees, palo_template, offset_beats=-2)
    else:
        pos_feats = {
            'freq_tonica_pos10':     float('nan'),
            'freq_bII_pos3':         float('nan'),
            'harmonic_entropy_mean': float('nan'),
        }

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
    bIII = float(chroma_rel[3])
    row["ratio_mayor_menor"] = float(chroma_rel[4] / bIII) if bIII != 0.0 else float("nan")
    for i in range(N_MFCC):
        row[f"mfcc_{i+1}_mean"] = float(mfcc_m[i])
        row[f"mfcc_{i+1}_std"]  = float(mfcc_s[i])

    return row


# ── Extracción por track (comportamiento original) ────────────────────────────

def extract_features(path: str, palo_template: dict | None = None) -> dict:
    y, sr  = librosa.load(path, sr=SR, mono=True)
    tonica = _detect_tonica(y, sr)
    return _extract_from_signal(y, sr, tonica, palo_template)


# ── Extracción por ventanas ───────────────────────────────────────────────────

def extract_windowed_features(
    path: str,
    window_sec: float = WINDOW_SEC,
    hop_sec: float    = HOP_SEC,
    palo_template: dict | None = None,
) -> list[dict]:
    """
    Extrae features por ventanas de `window_sec` con solapamiento de `hop_sec`.
    Tónica detectada una sola vez sobre el track completo y aplicada a todas las ventanas.
    Descarta la última ventana si dura menos de `window_sec`.
    """
    y, sr  = librosa.load(path, sr=SR, mono=True)
    tonica = _detect_tonica(y, sr)

    window_samples = int(window_sec * sr)
    hop_samples    = int(hop_sec * sr)

    windows = []
    start   = 0
    idx     = 0
    while start + window_samples <= len(y):
        y_win = y[start : start + window_samples]
        feats = _extract_from_signal(y_win, sr, tonica, palo_template)
        feats["window_idx"] = idx
        feats["start_sec"]  = round(start / sr, 3)
        windows.append(feats)
        start += hop_samples
        idx   += 1

    return windows


# ── Main: extracción por track (original) ────────────────────────────────────

def main():
    mp3s = sorted([
        os.path.join(AUDIO_DIR, f)
        for f in os.listdir(AUDIO_DIR)
        if f.lower().endswith(".mp3")
    ])
    print(f"Archivos encontrados: {len(mp3s)}")

    rows, errors = [], []

    for path in tqdm(mp3s, desc="Extrayendo features", unit="track"):
        fname = os.path.basename(path)
        label = parse_label(fname)
        try:
            template_key  = LABEL_TO_TEMPLATE.get(label, FALLBACK_TEMPLATE)
            palo_template = PALO_TEMPLATES[template_key]
            feats              = extract_features(path, palo_template=palo_template)
            feats["filename"]  = fname
            feats["label"]     = label
            feats["label_4class"] = label if label in TARGET_4 else "other"
            rows.append(feats)
        except Exception as exc:
            errors.append((fname, str(exc)))
            tqdm.write(f"  ERROR {fname}: {exc}")

    df   = pd.DataFrame(rows)
    cols = ["filename", "label", "label_4class"] + [
        c for c in df.columns if c not in ("filename", "label", "label_4class")
    ]
    df   = df[cols]
    df.to_csv(OUTPUT_CSV, index=False)

    print(f"\nGuardado: {OUTPUT_CSV}  ({df.shape[0]} filas × {df.shape[1]} columnas)")
    if errors:
        print(f"Errores ({len(errors)}): {[e[0] for e in errors]}")

    print("\nDistribución de palos:")
    print(df["label"].value_counts().to_string())
    key_cols = ["filename", "label", "tonica", "bII_energy", "bVII_energy",
                "f0_median_hz", "pct_voiced", "tempo_bpm"]
    print(f"\nPrimeras 5 filas (columnas clave):")
    print(df[key_cols].head().to_string(index=False))
    return df


# ── Main: extracción por ventanas ────────────────────────────────────────────

def main_windowed(window_sec=WINDOW_SEC, hop_sec=HOP_SEC, pilot=False, n_pilot=3):
    mp3s = sorted([
        os.path.join(AUDIO_DIR, f)
        for f in os.listdir(AUDIO_DIR)
        if f.lower().endswith(".mp3")
    ])

    target_mp3s = [
        (p, parse_label(os.path.basename(p)))
        for p in mp3s
        if parse_label(os.path.basename(p)) in TARGET_4
    ]

    if pilot:
        target_mp3s = target_mp3s[:n_pilot]
        print(f"[PILOT] {len(target_mp3s)} tracks · ventana={window_sec}s · hop={hop_sec}s")
    else:
        print(f"Procesando {len(target_mp3s)} tracks (4 palos) · ventana={window_sec}s · hop={hop_sec}s")

    rows, errors = [], []

    for path, label in tqdm(target_mp3s, desc="Extrayendo ventanas", unit="track"):
        fname    = os.path.basename(path)
        track_id = os.path.splitext(fname)[0]
        try:
            template_key  = LABEL_TO_TEMPLATE.get(label, FALLBACK_TEMPLATE)
            palo_template = PALO_TEMPLATES[template_key]
            windows       = extract_windowed_features(path, window_sec, hop_sec, palo_template)
            for w in windows:
                w["track_id"]     = track_id
                w["filename"]     = fname
                w["label"]        = label
                w["label_4class"] = label
                rows.append(w)
            tqdm.write(f"  ✓ {fname} [{label}]: {len(windows)} ventanas")
        except Exception as exc:
            errors.append((fname, str(exc)))
            tqdm.write(f"  ERROR {fname}: {exc}")

    df = pd.DataFrame(rows)
    meta_cols = ["track_id", "window_idx", "start_sec", "filename", "label", "label_4class"]
    feat_cols = [c for c in df.columns if c not in meta_cols]
    df        = df[meta_cols + feat_cols]

    if pilot:
        _pilot_report(df, feat_cols, n_pilot)
        return df

    df.to_csv(OUTPUT_WINDOWED, index=False)
    print(f"\nGuardado: {OUTPUT_WINDOWED}  ({df.shape[0]} filas × {df.shape[1]} columnas)")
    print(f"Tracks: {df.track_id.nunique()}  |  Ventanas totales: {len(df)}")
    print("\nVentanas por palo:")
    print(df.groupby("label").size().to_string())
    if errors:
        print(f"\nErrores ({len(errors)}): {[e[0] for e in errors]}")
    return df


def _pilot_report(df, feat_cols, n_pilot):
    print(f"\n{'='*60}")
    print(f"PILOT REPORT  ({df.track_id.nunique()} tracks)")
    print(f"{'='*60}")

    print(f"\nVentanas totales: {len(df)}")
    print("\nVentanas por track:")
    vcounts = df.groupby(["track_id", "label"])["window_idx"].count().rename("ventanas")
    print(vcounts.to_string())

    nan_counts = df[feat_cols].isna().sum()
    nan_counts = nan_counts[nan_counts > 0]
    print(f"\nNaN por columna:")
    if len(nan_counts):
        print(nan_counts.to_string())
    else:
        print("  Ningún NaN.")

    # Comparación con features de track completo (v3)
    key_feats = ["bII_energy", "bVII_energy", "tempo_bpm", "pct_voiced",
                 "spec_centroid_mean", "f0_median_hz"]
    try:
        df_v3 = pd.read_csv(os.path.expanduser("~/Desktop/cante100_features_v3.csv"))
        print(f"\nComparación media_ventanas vs. track_completo (features clave):")
        header = f"  {'track':<45} {'feature':<22} {'track_v3':>9}  {'win_mean':>9}  {'delta%':>7}"
        print(header)
        print("  " + "-" * (len(header) - 2))
        for tid in df.track_id.unique():
            fname_v3 = tid + ".mp3"
            row_v3   = df_v3[df_v3.filename == fname_v3]
            wins     = df[df.track_id == tid]
            label    = wins.iloc[0]["label"]
            n_wins   = len(wins)
            if row_v3.empty:
                print(f"  {tid}: no encontrado en v3")
                continue
            for feat in key_feats:
                if feat not in row_v3.columns or feat not in wins.columns:
                    continue
                v3_val   = float(row_v3[feat].values[0])
                win_mean = float(wins[feat].mean())
                delta    = ((win_mean - v3_val) / (abs(v3_val) + 1e-9)) * 100
                tid_label = f"{tid} [{label}, {n_wins}w]"
                print(f"  {tid_label:<45} {feat:<22} {v3_val:>9.3f}  {win_mean:>9.3f}  {delta:>+7.1f}%")
    except FileNotFoundError:
        print("  (cante100_features_v3.csv no encontrado — sin comparación)")


if __name__ == "__main__":
    if "--windowed" in sys.argv:
        main_windowed()
    elif "--pilot" in sys.argv:
        main_windowed(pilot=True)
    else:
        main()
