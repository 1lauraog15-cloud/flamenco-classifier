"""Compare librosa's tempo estimate with the manual annotations.

Reads the cleaned annotations in annotations/ and the estimate tempo_bpm in
cante100_features_v3.csv, and writes docs/tempo_vs_annotations.csv with one
row per annotated recording.

Measured pulse, in BPM, at the level that was tapped (12 pulses per compás):
- soleares, alegrías, bulerías: 60 / median inter-beat interval of the beats
  layer (one tap per pulse).
- seguiriyas: only the cycle start was tapped, so the pulse is 12 pulses per
  base cycle. The base cycle is the median of the cycles that are not
  stretched, a cycle being stretched when it lasts more than
  STRETCH_FACTOR times the 25th percentile of the cycles of that recording.
  The fraction of stretched cycles is reported alongside.

For each recording, the ratio estimate / measured pulse is matched to the
nearest metrical factor (on a log scale) and the residual is reported.

    python docs/tempo_vs_annotations.py
"""

import os

import numpy as np
import pandas as pd

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ANN = os.path.join(REPO_ROOT, "annotations")
CSV = os.path.join(REPO_ROOT, "cante100_features_v3.csv")
OUT = os.path.join(REPO_ROOT, "docs", "tempo_vs_annotations.csv")

PULSES_PER_CYCLE = 12
STRETCH_FACTOR = 1.3
FACTORS = {"x1": 1, "x2": 2, "x1/2": 1 / 2, "x3/2": 3 / 2, "x2/3": 2 / 3,
           "x3": 3, "x1/3": 1 / 3}


def measured_pulse(stem, label):
    if label == "seguiriyas":
        d = np.loadtxt(os.path.join(ANN, f"{stem}_downbeats.csv"))
        cyc = np.diff(d)
        stretched = cyc > STRETCH_FACTOR * np.percentile(cyc, 25)
        base = np.median(cyc[~stretched])
        return PULSES_PER_CYCLE * 60 / base, stretched.mean()
    b = np.loadtxt(os.path.join(ANN, f"{stem}_beats.csv"))
    return 60 / np.median(np.diff(b)), np.nan


def nearest_factor(ratio):
    name = min(FACTORS, key=lambda k: abs(np.log2(ratio / FACTORS[k])))
    return name, ratio / FACTORS[name] - 1


def main():
    feats = pd.read_csv(CSV)
    feats["stem"] = feats["filename"].str.removesuffix(".mp3")
    log = pd.read_csv(os.path.join(ANN, "annotation_log.csv"), dtype={"track_id": str})
    log = log[log["excerpt_start"].notna()]  # rows logged as not annotated
    annotated = feats[feats["stem"].str[:3].isin(log["track_id"])]

    rows = []
    for r in annotated.itertuples():
        pulse, stretched = measured_pulse(r.stem, r.label)
        ratio = r.tempo_bpm / pulse
        factor, resid = nearest_factor(ratio)
        rows.append({"track_id": r.stem[:3], "palo": r.label,
                     "measured_bpm": round(pulse, 1),
                     "estimated_bpm": round(r.tempo_bpm, 1),
                     "ratio": round(ratio, 3), "nearest_factor": factor,
                     "residual_pct": round(100 * resid, 1),
                     "stretched_cycles": round(stretched, 2)})
    t = pd.DataFrame(rows).sort_values("track_id")
    t.to_csv(OUT, index=False)

    print(t.to_string(index=False))
    print("\nNearest factor per palo")
    print(t.groupby("palo")["nearest_factor"].value_counts().unstack(fill_value=0)
          .to_string())
    print("\nMedian per palo (BPM)")
    print(t.groupby("palo")[["measured_bpm", "estimated_bpm"]].median().round(1)
          .sort_values("measured_bpm", ascending=False).to_string())
    for name, col in [("measured", "measured_bpm"), ("estimated", "estimated_bpm")]:
        v = t[col]
        print(f"{name:9s} range {v.min():.0f}-{v.max():.0f} BPM, "
              f"max/min {v.max() / v.min():.2f}, sd of log2 {np.log2(v).std(ddof=0):.3f}")


if __name__ == "__main__":
    main()
