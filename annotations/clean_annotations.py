"""Clean a pair of raw Sonic Visualiser exports (beats + downbeats).

Usage:
    python clean_annotations.py RAW_BEATS.csv RAW_DOWNBEATS.csv [--stem STEM] [--cycle N]
    python clean_annotations.py RAW_DOWNBEATS.csv [--stem STEM]   # downbeats only

Writes `<stem>_beats.csv` and `<stem>_downbeats.csv` next to this script
(time in seconds, one instant per row, no header) and prints every change, so
it can be copied into `annotation_log.csv`. The raw exports are not modified.

`--cycle` is the number of tapped beats between downbeats: 12 for soleares
and alegrías; 6 for bulerías, where the downbeat is tapped once per group of
six; 5 for seguiriyas, where the five uneven supports (2+2+3+3+2 of the
12-pulse count) are tapped instead of the 12 pulses.

Rules:
- beats: an instant closer than MIN_GAP_S to the previous one is a double tap
  and is dropped (the first is kept). In isochronous layers, a gap of about
  two beats (1.7–2.3 × the median) is a missed tap, and a beat is
  interpolated at its midpoint.
- downbeats: each instant is moved to the nearest beat. Instants further than
  half the median inter-beat interval from any beat (e.g. after the last beat)
  are dropped. Instants whose beat index is not on the dominant cycle phase
  are dropped, and so are duplicates landing on the same beat.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

MIN_GAP_S = 0.1
PULSES_PER_CYCLE = 12  # 12-pulse compás, used for the equivalent pulse rate
SEGUIRIYA_SUPPORTS = 5
OUT_DIR = Path(__file__).resolve().parent


def read_times(path):
    df = pd.read_csv(path, header=None)
    return np.sort(df.iloc[:, 0].astype(float).to_numpy())


def clean_beats(t, cycle):
    keep = np.r_[True, np.diff(t) >= MIN_GAP_S]
    for x in t[~keep]:
        print(f"  beats: doble pulsación eliminada en {x:.3f} s")
    t = t[keep]
    if cycle != SEGUIRIYA_SUPPORTS:
        # Only meaningful for isochronous beats; seguiriya beats are uneven
        # by design and are checked per cycle instead (see check_cycles).
        # A gap of about two beats is a missed tap: without the missing beat,
        # every downbeat after it would land one beat off the cycle phase.
        # The beat is interpolated at the midpoint and reported.
        ibi = np.diff(t)
        med = np.median(ibi)
        missed = np.where((ibi > 1.7 * med) & (ibi < 2.3 * med))[0]
        for i in missed:
            print(f"  beats: pulso no marcado entre {t[i]:.3f} y {t[i + 1]:.3f} s, "
                  f"interpolado en {(t[i] + t[i + 1]) / 2:.3f} s")
        t = np.sort(np.r_[t, (t[missed] + t[missed + 1]) / 2])
        ibi = np.diff(t)
        for i in np.where((ibi < 0.6 * med) | (ibi > 1.5 * med))[0]:
            print(f"  AVISO beats: {t[i]:.3f}–{t[i + 1]:.3f} s separados {ibi[i]:.3f} s "
                  f"(mediana {med:.3f} s); revisar a mano")
    return t


def snap_downbeats(d, beats, cycle):
    half_ibi = np.median(np.diff(beats)) / 2
    idx = []
    for x in d:
        j = int(np.argmin(np.abs(beats - x)))
        if abs(beats[j] - x) > half_ibi:
            print(f"  downbeats: {x:.3f} s eliminado (no hay pulso cerca)")
            continue
        idx.append((x, j))

    phases = [j % cycle for _, j in idx]
    main_phase = max(set(phases), key=phases.count)
    kept = []
    for x, j in idx:
        if j % cycle != main_phase:
            print(f"  downbeats: {x:.3f} s eliminado (fuera del ciclo de {cycle})")
        elif j in kept:
            print(f"  downbeats: {x:.3f} s eliminado (duplicado)")
        else:
            kept.append(j)
            print(f"  downbeats: {x:.3f} -> {beats[j]:.3f} s ({(beats[j] - x) * 1000:+.0f} ms)")
    return sorted(kept)


def check_cycles(kept_idx, cycle):
    gaps = np.diff(kept_idx)
    for a, g in zip(kept_idx[:-1], gaps):
        if g != cycle:
            print(f"  AVISO: {g} pulsos entre downbeats (índices {a}–{a + g}), "
                  f"se esperaban {cycle}; revisar a mano")


def pulses_between_downbeats(cycle):
    # Seguiriya supports (5) span a full 12-pulse cycle; otherwise one tapped
    # beat is one pulse (12 for soleá/alegrías, 6 for bulería half-cycles).
    return PULSES_PER_CYCLE if cycle == SEGUIRIYA_SUPPORTS else cycle


def report_cycles(downbeats, cycle):
    cyc = np.diff(downbeats)
    pulses = pulses_between_downbeats(cycle)
    print(f"  ciclo: mediana {np.median(cyc):.2f} s -> "
          f"{pulses * 60 / np.median(cyc):.1f} BPM ({pulses} pulsos entre downbeats; "
          f"CV del ciclo {cyc.std() / cyc.mean():.3f}, rango {cyc.min():.2f}–{cyc.max():.2f} s)")


def downbeats_only(path, a):
    stem = a.stem or Path(path).name.removesuffix("_downbeats.csv")
    d = read_times(path)
    for x in d[d < a.start]:
        print(f"  downbeats: {x:.3f} s eliminado (antes de --start {a.start})")
    d = d[d >= a.start]
    keep = np.r_[True, np.diff(d) >= MIN_GAP_S]
    for x in d[~keep]:
        print(f"  downbeats: doble pulsación eliminada en {x:.3f} s")
    d = d[keep]
    end = d[0] + a.max_len
    if (d > end).any():
        print(f"  downbeats: recortado a {a.max_len:.0f} s, {(d > end).sum()} marcas "
              f"después de {end:.3f} s eliminadas")
    d = d[d <= end]
    cyc = np.diff(d)
    med = np.median(cyc)
    for i in np.where((cyc < 0.5 * med) | (cyc > 1.75 * med))[0]:
        print(f"  AVISO: ciclo {d[i]:.3f}–{d[i + 1]:.3f} s dura {cyc[i]:.2f} s "
              f"(mediana {med:.2f} s); comprobar que no falta ni sobra una marca")

    np.savetxt(OUT_DIR / f"{stem}_downbeats.csv", d, fmt="%.9f")
    print(f"\n{stem} (solo downbeats)")
    print(f"  fragmento: {d[0]:.2f}–{d[-1]:.2f} s, downbeats: {len(d)}")
    if len(d) > 1:
        report_cycles(d, a.cycle)


def main():
    p = argparse.ArgumentParser()
    # Two files: beats and downbeats. One file: downbeats only, for passages
    # where the cycle start can be tapped but the beats inside it cannot.
    p.add_argument("files", nargs="+", metavar="RAW.csv")
    # The stem should match the audio filename; pass it explicitly when the
    # exported files were named differently.
    p.add_argument("--stem")
    p.add_argument("--cycle", type=int, default=PULSES_PER_CYCLE)
    # Stray taps before the excerpt (tests, false starts) are dropped with
    # --start; the protocol caps excerpts at 60 s, enforced with --max-len.
    p.add_argument("--start", type=float, default=0.0)
    p.add_argument("--max-len", type=float, default=60.0)
    a = p.parse_args()

    if len(a.files) == 1:
        downbeats_only(a.files[0], a)
        return
    a.raw_beats, a.raw_downbeats = a.files[:2]
    stem = a.stem or Path(a.raw_beats).name.removesuffix("_beats.csv")
    raw = read_times(a.raw_beats)
    for x in raw[raw < a.start]:
        print(f"  beats: {x:.3f} s eliminado (antes de --start {a.start})")
    raw = raw[raw >= a.start]
    end = raw[0] + a.max_len
    if (raw > end).any():
        print(f"  beats: recortado a {a.max_len:.0f} s, {(raw > end).sum()} pulsos "
              f"después de {end:.3f} s eliminados")
    beats = clean_beats(raw[raw <= end], a.cycle)
    raw_down = read_times(a.raw_downbeats)
    if len(raw_down) > len(beats) / 2:
        # A real downbeat layer has one instant per cycle; this many means the
        # beats layer was exported twice under the downbeats name.
        sys.exit(f"ERROR: {len(raw_down)} downbeats para {len(beats)} beats; "
                 "¿se exportó la capa beats dos veces?")
    kept_idx = snap_downbeats(raw_down, beats, a.cycle)
    check_cycles(kept_idx, a.cycle)
    downbeats = beats[kept_idx]

    np.savetxt(OUT_DIR / f"{stem}_beats.csv", beats, fmt="%.9f")
    np.savetxt(OUT_DIR / f"{stem}_downbeats.csv", downbeats, fmt="%.9f")

    print(f"\n{stem}")
    print(f"  fragmento: {beats[0]:.2f}–{beats[-1]:.2f} s")
    print(f"  beats: {len(beats)}, downbeats: {len(downbeats)}")
    if a.cycle != SEGUIRIYA_SUPPORTS:
        ibi = np.diff(beats)
        print(f"  pulso: {60 / np.median(ibi):.1f} BPM (CV del IBI {ibi.std() / ibi.mean():.3f})")
    if len(downbeats) > 1:
        report_cycles(downbeats, a.cycle)


if __name__ == "__main__":
    main()
