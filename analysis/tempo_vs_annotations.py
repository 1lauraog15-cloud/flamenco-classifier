"""Compare librosa's tempo estimate with the manual annotations.

Reproduces section 4 of docs/tempo_estimation_flamenco.md. Reads the cleaned
annotations in annotations/ and the estimate tempo_bpm in
cante100_features_v3.csv, and writes analysis/tempo_vs_annotations.csv with
one row per annotated recording.

Measured pulse, in BPM, at the level of the 12-pulse count:
- soleares, alegrías, bulerías: 60 / median inter-beat interval of the beats
  layer (one tap per pulse). The coefficient of variation of the inter-beat
  interval is reported as a measure of steadiness (protocol §7).
- seguiriyas: only the cycle start was tapped, so the pulse is 12 pulses per
  base cycle. The base cycle is the median of the cycles that are not
  stretched, a cycle being stretched when it lasts more than
  STRETCH_FACTOR times the 25th percentile of the cycles of that recording.
  The fraction of stretched cycles is reported alongside.

For each recording, the ratio estimate / measured pulse is matched to the
nearest metrical factor (on a log scale) and the residual is reported.

    python analysis/tempo_vs_annotations.py
"""

import itertools

import numpy as np
import pandas as pd
from scipy import stats

from tempo_common import ANN_DIR, FACTORS, FEATURES_CSV, PULSES_PER_CYCLE, REPO_ROOT

OUT = REPO_ROOT / "analysis" / "tempo_vs_annotations.csv"
STRETCH_FACTOR = 1.3


def measured_pulse(stem, label):
    """Return (pulse in BPM, IBI coefficient of variation, fraction of stretched cycles)."""
    if label == "seguiriyas":
        d = np.loadtxt(ANN_DIR / f"{stem}_downbeats.csv")
        cyc = np.diff(d)
        stretched = cyc > STRETCH_FACTOR * np.percentile(cyc, 25)
        base = np.median(cyc[~stretched])
        return PULSES_PER_CYCLE * 60 / base, np.nan, stretched.mean()
    ibi = np.diff(np.loadtxt(ANN_DIR / f"{stem}_beats.csv"))
    return 60 / np.median(ibi), ibi.std() / ibi.mean(), np.nan


def nearest_factor(ratio):
    name = min(FACTORS, key=lambda k: abs(np.log2(ratio / FACTORS[k])))
    return name, ratio / FACTORS[name] - 1


def exact_mannwhitney(x, y):
    """Two-sided p of the Mann-Whitney U over all splits of the pooled values (handles ties)."""
    pooled = np.r_[x, y]
    u_obs = stats.mannwhitneyu(x, y).statistic
    centre = len(x) * len(y) / 2
    us = []
    for idx in itertools.combinations(range(len(pooled)), len(x)):
        mask = np.zeros(len(pooled), bool)
        mask[list(idx)] = True
        us.append(stats.mannwhitneyu(pooled[mask], pooled[~mask]).statistic)
    us = np.array(us)
    return u_obs, np.mean(np.abs(us - centre) >= abs(u_obs - centre) - 1e-9)


def build_table():
    feats = pd.read_csv(FEATURES_CSV)
    feats["stem"] = feats["filename"].str.removesuffix(".mp3")
    log = pd.read_csv(ANN_DIR / "annotation_log.csv", dtype={"track_id": str})
    skipped = log.loc[log["excerpt_start"].isna(), "track_id"].tolist()
    log = log[log["excerpt_start"].notna()]
    annotated = feats[feats["stem"].str[:3].isin(log["track_id"])]

    rows = []
    for r in annotated.itertuples():
        pulse, ibi_cv, stretched = measured_pulse(r.stem, r.label)
        ratio = r.tempo_bpm / pulse
        factor, resid = nearest_factor(ratio)
        rows.append({"track_id": r.stem[:3], "palo": r.label,
                     "measured_bpm": pulse, "estimated_bpm": r.tempo_bpm,
                     "ratio": ratio, "nearest_factor": factor,
                     "residual_pct": 100 * resid, "ibi_cv": ibi_cv,
                     "stretched_cycles": stretched})
    return pd.DataFrame(rows).sort_values("track_id").reset_index(drop=True), skipped


def main():
    t, skipped = build_table()
    t.round({"measured_bpm": 1, "estimated_bpm": 1, "ratio": 3, "residual_pct": 1,
             "ibi_cv": 3, "stretched_cycles": 2}).to_csv(OUT, index=False)

    print(f"{len(t)} recordings; logged as not annotated: {', '.join(skipped) or 'none'}\n")
    with pd.option_context("display.width", 120):
        print(t.round(3).to_string(index=False))

    print("\nRange per palo (BPM) and ratio estimate / measured")
    g = t.groupby("palo")
    print(pd.concat([g["measured_bpm"].agg(["min", "max"]).add_prefix("measured_"),
                     g["estimated_bpm"].agg(["min", "max"]).add_prefix("estimated_"),
                     g["ratio"].agg(["min", "max"]).add_prefix("ratio_")], axis=1)
          .round(3).to_string())
    print("\nNearest factor per palo")
    print(g["nearest_factor"].value_counts().unstack(fill_value=0).to_string())
    print("\nMedian per palo (BPM)")
    print(g[["measured_bpm", "estimated_bpm"]].median().round(1)
          .sort_values("measured_bpm", ascending=False).to_string())

    print("\nSpread over the 20 recordings")
    for name, col in [("measured", "measured_bpm"), ("estimated", "estimated_bpm")]:
        v = t[col].to_numpy()
        print(f"  {name:9s} {v.min():.0f}-{v.max():.0f} BPM, max/min {v.max() / v.min():.2f}, "
              f"sd of log2 {np.log2(v).std():.3f}, geometric mean {2 ** np.log2(v).mean():.1f}")
    sd = [np.log2(t[c]).std() for c in ("measured_bpm", "estimated_bpm")]
    print(f"  ratio of the two sds: {sd[0] / sd[1]:.2f}")
    rho, p = stats.spearmanr(t["measured_bpm"], t["estimated_bpm"])
    print(f"  Spearman rho {rho:.2f} (p = {p:.2f})")

    print("\nBulerías against soleares, exact Mann-Whitney test (two-sided)")
    bul, sol = (t[t["palo"] == p] for p in ("bulerias", "soleares"))
    for name, col in [("measured", "measured_bpm"), ("estimated", "estimated_bpm")]:
        u, p = exact_mannwhitney(bul[col].to_numpy(), sol[col].to_numpy())
        print(f"  {name:9s} U = {u:.1f}, p = {p:.4f}")

    print("\nIBI coefficient of variation (beat-annotated recordings)")
    print(g["ibi_cv"].agg(["min", "median", "max"]).dropna().round(3).to_string())


if __name__ == "__main__":
    main()
