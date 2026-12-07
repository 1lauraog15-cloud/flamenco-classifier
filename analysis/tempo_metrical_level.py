"""Reproduce sections 2 and 5 of docs/tempo_estimation_flamenco.md.

Section 2: the values taken by tempo_bpm (librosa's default estimate, in
cante100_features_v3.csv) over the 100 recordings, and their relation to the
integer lags of the onset autocorrelation.

Section 5: the range-based method of the October 2026 version of the note.
For each of the 40 recordings of the four target palos, the multiple of the
estimate (x1, x2, x1/2, x3/2, x2/3, x3, x1/3) that falls inside a reference
pulse range for its palo; when several multiples fit, the one closest to the
centre of the range is taken. The note compares the result with the factors
measured against the manual annotations (analysis/tempo_vs_annotations.py).

    python analysis/tempo_metrical_level.py
"""

import numpy as np
import pandas as pd

from tempo_common import FACTORS, FEATURES_CSV, HOP, SR

# Approximate reference pulse ranges (BPM, at the level of the 12-pulse
# count) from flamenco teaching practice. Bulerías is usually given as
# "180-240+"; 240 is used. Section 5 of the note shows that the annotated
# pulse lies above these ranges in soleares, seguiriyas and bulerías.
RANGES = {
    "soleares":   (70, 120),
    "alegrias":   (130, 170),
    "seguiriyas": (130, 190),
    "bulerias":   (180, 240),
}
LAG_TO_BPM = 60 * SR / HOP


def fitting_factors(tempo, palo):
    lo, hi = RANGES[palo]
    return {k: f for k, f in FACTORS.items() if lo <= tempo * f <= hi}


def correction(tempo, palo):
    fits = fitting_factors(tempo, palo)
    if not fits:
        return "none", np.nan
    centre = sum(RANGES[palo]) / 2
    name = min(fits, key=lambda k: abs(tempo * fits[k] - centre))
    return name, tempo * fits[name]


def section_2(df):
    tempo = df["tempo_bpm"]
    values = np.sort(tempo.round(3).unique())
    lags = LAG_TO_BPM / tempo
    print(f"Distinct tempo values over the {len(df)} recordings: {len(values)}")
    print(f"Largest distance of LAG_TO_BPM / tempo from an integer: "
          f"{np.abs(lags - lags.round()).max():.1e} lags")
    top = tempo.round(3).value_counts()
    target = df["label"].isin(RANGES)
    v = top.index[0]
    print(f"Most frequent value {tempo[tempo.round(3) == v].iloc[0]:.4f} BPM: {top.iloc[0]} of {len(df)} recordings, "
          f"{(tempo[target].round(3) == v).sum()} of the {target.sum()} target recordings")
    print("Values taken, with the lag and the distance to the next faster value:")
    for x in values:
        lag = round(LAG_TO_BPM / x)
        print(f"  {x:7.2f} BPM  lag {lag:2d}  next {LAG_TO_BPM / (lag - 1) - x:5.1f} BPM")


def section_5(df):
    t = df[df["label"].isin(RANGES)].copy()
    t["factor"] = [correction(r.tempo_bpm, r.label)[0] for r in t.itertuples()]
    t["n_fitting"] = [len(fitting_factors(r.tempo_bpm, r.label)) for r in t.itertuples()]
    t["fits_x1"] = [RANGES[r.label][0] <= r.tempo_bpm <= RANGES[r.label][1]
                    for r in t.itertuples()]

    print(f"\nRange-based correction per palo ({len(t)} recordings)")
    print(t.groupby("label")["factor"].value_counts().unstack(fill_value=0).to_string())
    print("\nNumber of factors that fit the range, per recording")
    print(t.groupby("label")["n_fitting"].value_counts().unstack(fill_value=0).to_string())
    print("\nRecordings whose estimate already lies inside the range")
    print(t.groupby("label")["fits_x1"].sum().to_string())
    print("\nRecordings that fit none of the factors")
    print(t.loc[t["factor"] == "none", ["filename", "tempo_bpm"]].to_string(index=False))


def main():
    df = pd.read_csv(FEATURES_CSV)
    section_2(df)
    section_5(df)


if __name__ == "__main__":
    main()
