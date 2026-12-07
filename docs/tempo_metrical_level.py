"""Reproduce sections 2 and 5 of docs/tempo_estimation_flamenco.md.

Section 2: number of distinct values of tempo_bpm over the 100 recordings.

Section 5: the range-based method. For each of the 40 recordings of the four
target palos, the multiple of librosa's estimate (tempo_bpm in
cante100_features_v3.csv) that falls inside the reference pulse range of its
palo (x1, x2, x1/2, x3/2, x2/3, x3, x1/3). When several multiples fit, the one
closest to the centre of the range is taken. Section 5 of the note compares
this with the factors measured against the manual annotations
(docs/tempo_vs_annotations.py).

    python docs/tempo_metrical_level.py
"""

import os

import numpy as np
import pandas as pd

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV = os.path.join(REPO_ROOT, "cante100_features_v3.csv")

# Reference pulse ranges (BPM, pulses of the 12-beat compás) used in flamenco
# teaching practice; approximate. Bulerías is given as "180-240+"; 240 is used.
RANGES = {
    "soleares":   (70, 120),
    "alegrias":   (130, 170),
    "seguiriyas": (130, 190),
    "bulerias":   (180, 240),
}
FACTORS = {"x1": 1, "x2": 2, "x1/2": 1 / 2, "x3/2": 3 / 2, "x2/3": 2 / 3,
           "x3": 3, "x1/3": 1 / 3}


def correction(tempo, palo):
    lo, hi = RANGES[palo]
    centre = (lo + hi) / 2
    fits = {k: f for k, f in FACTORS.items() if lo <= tempo * f <= hi}
    if not fits:
        return "none", np.nan
    name = min(fits, key=lambda k: abs(tempo * fits[k] - centre))
    return name, tempo * fits[name]


def main():
    df = pd.read_csv(CSV)
    print("Distinct tempo values over the 100 recordings:",
          df["tempo_bpm"].round(3).nunique())

    t = df[df["label"].isin(RANGES)].copy()
    t["factor"] = [correction(r.tempo_bpm, r.label)[0] for r in t.itertuples()]
    t["fits_x1"] = [RANGES[r.label][0] <= r.tempo_bpm <= RANGES[r.label][1]
                    for r in t.itertuples()]

    print("\nRange-based correction per palo (40 recordings)")
    print(t.groupby("label")["factor"].value_counts().unstack(fill_value=0)
          .to_string())
    print("\nRecordings whose estimate already lies inside the range")
    print(t.groupby("label")["fits_x1"].sum().to_string())
    print("\nRecordings that fit none of the factors")
    print(t.loc[t["factor"] == "none", ["filename", "tempo_bpm"]].to_string(index=False))


if __name__ == "__main__":
    main()
