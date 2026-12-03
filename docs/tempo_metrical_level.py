"""Reproduce sections 3 and 4 of docs/tempo_estimation_flamenco.md.

Reads the tempo estimated by librosa for each recording (tempo_bpm in
cante100_features_v3.csv) and finds the multiple (x1, x2, x1/2, x3/2, x2/3,
x3, x1/3) that brings it inside the expected pulse range of its palo. When
several multiples fit, the one closest to the centre of the range is taken.

    python docs/tempo_metrical_level.py
"""

import os

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV = os.path.join(REPO_ROOT, "cante100_features_v3.csv")

# Expected pulse per palo (BPM), from performance practice
RANGES = {
    "soleares":   (65, 100),
    "seguiriyas": (60, 100),
    "bulerias":   (170, 260),
    "alegrias":   (130, 180),
}
FACTORS = {"x1": 1, "x2": 2, "x1/2": 1 / 2, "x3/2": 3 / 2, "x2/3": 2 / 3,
           "x3": 3, "x1/3": 1 / 3}


def correction(tempo, palo):
    lo, hi = RANGES[palo]
    centre = (lo + hi) / 2
    fits = {k: f for k, f in FACTORS.items() if lo <= tempo * f <= hi}
    if not fits:
        return None, np.nan
    name = min(fits, key=lambda k: abs(tempo * fits[k] - centre))
    return name, tempo * fits[name]


def main():
    df = pd.read_csv(CSV)
    t = df[df["label"].isin(RANGES)].copy()
    fixed = [correction(r.tempo_bpm, r.label) for r in t.itertuples()]
    t["factor"] = [f for f, _ in fixed]
    t["pulse"] = [float(v) for _, v in fixed]

    print("Distinct tempo values over the 100 recordings:",
          df["tempo_bpm"].round(3).nunique())

    print("\n3. Correction needed per palo")
    print(t.groupby("label")["factor"].value_counts().unstack(fill_value=0)
          .to_string())

    print("\n4. Compression")
    for name, col in [("musical pulse", "pulse"), ("estimator output", "tempo_bpm")]:
        v = t[col]
        print(f"  {name:17s} range {v.min():.0f}-{v.max():.0f} BPM, "
              f"max/min {v.max() / v.min():.2f}, "
              f"sd of log2 {np.log2(v).std(ddof=0):.3f}")
    print(f"  geometric mean of the estimator output: "
          f"{np.exp(np.log(t['tempo_bpm']).mean()):.1f} BPM")
    rho, p = spearmanr(t["pulse"], t["tempo_bpm"])
    print(f"  Spearman rho (musical pulse vs estimate) = {rho:.3f}, p = {p:.3f}")

    print("\n   Median per palo (BPM)")
    print(t.groupby("label")[["pulse", "tempo_bpm"]].median().round(0)
          .rename(columns={"pulse": "musical", "tempo_bpm": "estimator"})
          .to_string())

    bul = t.loc[t["label"] == "bulerias", "tempo_bpm"]
    sol = t.loc[t["label"] == "soleares", "tempo_bpm"]
    print(f"\n5. Bulerías vs soleá on the raw estimates: Mann-Whitney "
          f"p = {mannwhitneyu(bul, sol, alternative='two-sided').pvalue:.3f}")


if __name__ == "__main__":
    main()
