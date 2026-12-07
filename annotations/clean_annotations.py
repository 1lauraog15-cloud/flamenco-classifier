"""Clean raw Sonic Visualiser exports of the beats and downbeats layers.

Usage:
    python clean_annotations.py RAW_BEATS.csv RAW_DOWNBEATS.csv [--stem STEM] [--cycle N]
    python clean_annotations.py RAW_DOWNBEATS.csv [--stem STEM]   # downbeats only

Writes `<stem>_beats.csv` and `<stem>_downbeats.csv` (time in seconds, one
instant per row, no header) to the output directory, by default the directory
of this script, and prints every change made. The raw exports are not
modified. `rebuild_annotations.py` holds the options used for each recording.

`--cycle` is the number of tapped beats between downbeats: 12 for soleares
and alegrías; 6 for bulerías, where the downbeat is tapped once per group of
six; 5 for seguiriyas, where the cycle spans the five uneven supports
(2+2+3+3+2 of the 12-pulse count).

Rules:
- beats: an instant closer than MIN_GAP_S to the previous one is a double tap
  and is dropped (the first is kept). In isochronous layers, a gap of
  1.7-2.3 times the median interval is a missed tap, and a beat is
  interpolated at its midpoint.
- downbeats: each instant is moved to the nearest beat. Instants further than
  half the median inter-beat interval from any beat (e.g. after the last beat)
  are dropped. Instants whose beat index is not on the dominant cycle phase
  are dropped, and so are duplicates landing on the same beat.
- both layers: instants before --start are dropped, and the excerpt is cut
  --max-len seconds after its first instant.
"""

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

MIN_GAP_S = 0.1
MISSED_TAP = (1.7, 2.3)  # gap, in median intervals, read as one missed tap
PULSES_PER_CYCLE = 12
SEGUIRIYA_SUPPORTS = 5
ANN_DIR = Path(__file__).resolve().parent


class AnnotationError(ValueError):
    """Raised when an export cannot be cleaned without a manual decision."""


def read_times(path):
    try:
        df = pd.read_csv(path, header=None)
    except pd.errors.EmptyDataError:
        raise AnnotationError(f"{path}: empty file") from None
    return np.sort(df.iloc[:, 0].astype(float).to_numpy())


def default_stem(path):
    """File name without the layer suffix, e.g. `021_X_Soleares_Beats.csv` -> `021_X_Soleares`."""
    return re.sub(r"_(beats|downbeats).*$", "", Path(path).name, flags=re.IGNORECASE)


def trim(t, start, max_len, layer):
    for x in t[t < start]:
        print(f"  {layer}: {x:.3f} s dropped (before --start {start:g})")
    t = t[t >= start]
    if len(t) == 0:
        raise AnnotationError(f"no {layer} at or after --start {start:g}")
    end = t[0] + max_len
    if (t > end).any():
        print(f"  {layer}: cut at {max_len:g} s, {(t > end).sum()} instants "
              f"after {end:.3f} s dropped")
    return t[t <= end]


def drop_double_taps(t, layer):
    keep = np.r_[True, np.diff(t) >= MIN_GAP_S]
    for x in t[~keep]:
        print(f"  {layer}: double tap dropped at {x:.3f} s")
    return t[keep]


def clean_beats(t, cycle):
    t = drop_double_taps(t, "beats")
    if len(t) < 2:
        raise AnnotationError("fewer than two beats")
    if cycle != SEGUIRIYA_SUPPORTS:
        # Only meaningful for isochronous beats; seguiriya supports are uneven
        # by design. Without the missing beat, every downbeat after it would
        # land one beat off the cycle phase.
        ibi = np.diff(t)
        med = np.median(ibi)
        lo, hi = MISSED_TAP
        missed = np.where((ibi > lo * med) & (ibi < hi * med))[0]
        for i in missed:
            print(f"  beats: missed tap between {t[i]:.3f} and {t[i + 1]:.3f} s, "
                  f"interpolated at {(t[i] + t[i + 1]) / 2:.3f} s")
        t = np.sort(np.r_[t, (t[missed] + t[missed + 1]) / 2])
        ibi = np.diff(t)
        for i in np.where((ibi < 0.6 * med) | (ibi > 1.5 * med))[0]:
            print(f"  WARNING beats: {t[i]:.3f}-{t[i + 1]:.3f} s are {ibi[i]:.3f} s apart "
                  f"(median {med:.3f} s); check by hand")
    return t


def snap_downbeats(d, beats, cycle):
    """Return the indices of the beats kept as downbeats."""
    half_ibi = np.median(np.diff(beats)) / 2
    idx = []
    for x in d:
        j = int(np.argmin(np.abs(beats - x)))
        if abs(beats[j] - x) > half_ibi:
            print(f"  downbeats: {x:.3f} s dropped (no beat nearby)")
            continue
        idx.append((x, j))
    if not idx:
        raise AnnotationError("no downbeat lies within half a beat of the beats layer")

    phases = [j % cycle for _, j in idx]
    main_phase = max(sorted(set(phases)), key=phases.count)
    kept = []
    for x, j in idx:
        if j % cycle != main_phase:
            print(f"  downbeats: {x:.3f} s dropped (off the {cycle}-beat phase)")
        elif j in kept:
            print(f"  downbeats: {x:.3f} s dropped (duplicate)")
        else:
            kept.append(j)
            print(f"  downbeats: {x:.3f} -> {beats[j]:.3f} s ({(beats[j] - x) * 1000:+.0f} ms)")
    if len(kept) < 0.8 * len(idx):
        counts = {p: phases.count(p) for p in sorted(set(phases))}
        print(f"  WARNING: {len(idx) - len(kept)} of {len(idx)} downbeats dropped; "
              f"downbeats per phase {counts}")
    return sorted(kept)


def check_cycles(kept_idx, cycle):
    for a, g in zip(kept_idx[:-1], np.diff(kept_idx)):
        if g != cycle:
            print(f"  WARNING: {g} beats between downbeats (indices {a}-{a + g}), "
                  f"expected {cycle}; check by hand")


def pulses_between_downbeats(cycle):
    # The five seguiriya supports span a full 12-pulse cycle; otherwise one
    # tapped beat is one pulse (12 for soleares and alegrías, 6 for the
    # bulería half-cycle).
    return PULSES_PER_CYCLE if cycle == SEGUIRIYA_SUPPORTS else cycle


def report_cycles(downbeats, cycle):
    cyc = np.diff(downbeats)
    pulses = pulses_between_downbeats(cycle)
    print(f"  cycle: median {np.median(cyc):.2f} s -> "
          f"{pulses * 60 / np.median(cyc):.1f} BPM ({pulses} pulses between downbeats; "
          f"CV {cyc.std() / cyc.mean():.3f}, range {cyc.min():.2f}-{cyc.max():.2f} s)")


def clean_pair(raw_beats, raw_downbeats, cycle=PULSES_PER_CYCLE, start=0.0, max_len=60.0):
    """Clean a beats layer and the downbeats tapped over it."""
    beats = clean_beats(trim(raw_beats, start, max_len, "beats"), cycle)
    if len(raw_downbeats) > len(beats) / 2:
        # A real downbeat layer has one instant per cycle; this many means the
        # beats layer was exported again under the downbeats name.
        raise AnnotationError(f"{len(raw_downbeats)} downbeats for {len(beats)} beats; "
                              "was the beats layer exported twice?")
    kept_idx = snap_downbeats(raw_downbeats, beats, cycle)
    check_cycles(kept_idx, cycle)
    return beats, beats[kept_idx]


def clean_downbeats_only(raw, start=0.0, max_len=60.0):
    """Clean a downbeats layer tapped without a beats layer (seguiriyas)."""
    d = trim(drop_double_taps(raw, "downbeats"), start, max_len, "downbeats")
    if len(d) < 2:
        raise AnnotationError("fewer than two downbeats")
    cyc = np.diff(d)
    med = np.median(cyc)
    for i in np.where((cyc < 0.5 * med) | (cyc > 1.75 * med))[0]:
        print(f"  WARNING: cycle {d[i]:.3f}-{d[i + 1]:.3f} s lasts {cyc[i]:.2f} s "
              f"(median {med:.2f} s); check that no instant is missing or extra")
    return d


def write(stem, out_dir, beats=None, downbeats=None):
    out_dir = Path(out_dir)
    if beats is not None:
        np.savetxt(out_dir / f"{stem}_beats.csv", beats, fmt="%.9f")
    np.savetxt(out_dir / f"{stem}_downbeats.csv", downbeats, fmt="%.9f")


def run(files, stem=None, cycle=PULSES_PER_CYCLE, start=0.0, max_len=60.0, out_dir=ANN_DIR):
    """Clean one recording and write the result; `files` is [beats, downbeats] or [downbeats]."""
    stem = stem or default_stem(files[0])
    if len(files) == 1:
        d = clean_downbeats_only(read_times(files[0]), start, max_len)
        write(stem, out_dir, downbeats=d)
        print(f"\n{stem} (downbeats only)")
        print(f"  excerpt: {d[0]:.2f}-{d[-1]:.2f} s, downbeats: {len(d)}")
        report_cycles(d, cycle)
        return

    beats, downbeats = clean_pair(read_times(files[0]), read_times(files[1]),
                                  cycle, start, max_len)
    write(stem, out_dir, beats, downbeats)
    print(f"\n{stem}")
    print(f"  excerpt: {beats[0]:.2f}-{beats[-1]:.2f} s")
    print(f"  beats: {len(beats)}, downbeats: {len(downbeats)}")
    if cycle != SEGUIRIYA_SUPPORTS:
        ibi = np.diff(beats)
        print(f"  pulse: {60 / np.median(ibi):.1f} BPM (CV of the inter-beat interval "
              f"{ibi.std() / ibi.mean():.3f})")
    if len(downbeats) > 1:
        report_cycles(downbeats, cycle)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Clean raw Sonic Visualiser exports of one recording.")
    parser.add_argument("files", nargs="+", metavar="RAW.csv",
                        help="beats and downbeats exports, or a downbeats export alone "
                             "when only the cycle start was tapped")
    parser.add_argument("--stem", help="output name; should match the audio file name "
                                       "(default: raw name without the layer suffix)")
    parser.add_argument("--cycle", type=int, default=PULSES_PER_CYCLE,
                        help="tapped beats between downbeats: 12, 6 (bulerías) "
                             "or 5 (seguiriyas)")
    parser.add_argument("--start", type=float, default=0.0,
                        help="drop instants before this time, in seconds (stray taps)")
    parser.add_argument("--max-len", type=float, default=60.0,
                        help="excerpt length cap, in seconds")
    parser.add_argument("--out-dir", type=Path, default=ANN_DIR)
    args = parser.parse_args(argv)
    if len(args.files) > 2:
        parser.error("give one or two files")
    try:
        run(args.files, args.stem, args.cycle, args.start, args.max_len, args.out_dir)
    except AnnotationError as e:
        sys.exit(f"ERROR: {e}")


if __name__ == "__main__":
    main()
