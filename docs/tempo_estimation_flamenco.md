# Tempo priors invert the metrical ordering of flamenco palos

**Laura Ortega**, working note, October 2026

## Summary

Standard automatic tempo estimation, applied to a corpus of flamenco cante,
does not merely add noise to the tempo of each recording: it reorders the
palos with respect to one another. On 40 recordings from cante100 spanning
four palos, the estimator compresses a true pulse range of 69–235 BPM into an
output range of 89–172 BPM (a 2.7-fold contraction toward a geometric mean of
127.9 BPM), and in doing so reports *bulerías* as slower than *soleá*, which
reverses the musical relation between the two.

The mechanism is identifiable. Librosa's `feature.tempo` weights the
autocorrelation of the onset-strength envelope by a log-normal prior centred on
120 BPM. Palos whose pulse falls well above that centre are pulled down; palos
well below it are pulled up. Because flamenco palos sit on both sides of the
centre, the compression does not preserve their order.

A second, independent artefact was also found and corrected: the same estimator
quantises its output to integer autocorrelation lags, yielding only 17 distinct
tempo values across 100 recordings. That artefact is real but minor, and fixing
it does not address the ordering problem.

## 1. Context

The observations arose while building a four-palo audio classifier
(soleá, seguiriya, bulería, alegrías; Random Forest over 47 features;
F1-macro 0.645). A feature ablation showed that four features carry
most of the model: `bII_energy`, `bVII_energy`, `ratio_mayor_menor` and
`tempo_bpm` reach F1-macro 0.66 on their own, against 0.61 for all 47
(means over 20 different 5-fold splits; notebook §5.3). Without
`tempo_bpm`, the other three fall to 0.31, close to chance (0.25). Tempo is
therefore not a peripheral descriptor here; the model depends on it, which is
what makes its behaviour worth examining.

## 2. Quantisation to integer lags

Across the 100 cante100 recordings, `tempo_bpm` takes only **17 distinct
values**. All seventeen satisfy

    tempo = 60 · (sr / hop) / lag,    lag ∈ ℕ

with sr = 22050 and hop = 512, to a maximum deviation of 0.005 BPM. The
estimates are quantised to the integer lag bins of the onset-envelope
autocorrelation. Six recordings share the value 143.55 BPM exactly.

The resulting resolution is coarse at flamenco tempi: 4.7 BPM per bin at
108 BPM, 6.8 BPM at 130 BPM, and 10.8 BPM at 161 BPM.

**Correction.** Fitting a parabola to the three autocorrelation samples around
the selected lag recovers the sub-bin maximum. The order of operations matters:
the prior must select the peak first. Interpolating around a plain argmax
instead locks onto a competing peak at two-thirds of the true period (a direct
consequence of the ternary groups in the 3+3+2+2+2 subdivision) and fails on
three of eight synthetic test tempi.

On synthetic onset trains with 3+3+2+2+2 grouping, across 33 distinct tempi:

| method | distinct values returned | mean absolute error |
|---|---|---|
| default | 18 | 1.51 BPM |
| with sub-bin interpolation | 33 | 0.53 BPM |

On the 100 real recordings, distinct values rise from 14 to 81. No recording
moves by more than 3.1 BPM, and per-palo medians are unchanged (soleares
129.52 → 129.47; bulerías 126.12 → 125.55).

The grid is an artefact, it is now removed, and removing it changes nothing
about the ordering of the palos. The substantive problem lies elsewhere.

## 3. Metrical level, not precision

The 40 recordings of the four target palos were compared against pulse ranges
established from performance practice (see §5 on the status of these ranges):

| palo | expected pulse (BPM) |
|---|---|
| soleá | 65–100 |
| soleá por bulerías | 100–135 |
| bulerías | 170–260 |
| alegrías | 130–180 |
| seguiriya | 60–100 |

For each recording, the multiple of the reported tempo that falls inside its
palo's range was identified (×1, ×2, ×1/2, ×3/2, ×2/3, ×3 or ×1/3; when more
than one fits, the one closest to the centre of the range):

| palo | ×1 (correct) | correction required |
|---|---|---|
| alegrías | 10/10 | none |
| bulerías | 0/10 | ×2 (3), ×3/2 (7) |
| soleares | 0/10 | ×1/2 (4), ×2/3 (6) |
| seguiriyas | 2/10 | ×2/3 (8) |

Two things follow. First, the errors are **systematic by palo and opposite in
direction**: bulerías are consistently underestimated, soleares consistently
overestimated, alegrías consistently correct. Second, the dominant correction
factors are 3/2 and 2/3 rather than powers of two. This is not octave error in
the usual sense; it is selection of a metrical level related by a ternary
ratio, which is what the mixed binary/ternary grouping of the 12-beat compás
makes available to the autocorrelation.

## 4. Compression and reordering

Taking the corrected values as the musical pulse:

| | range | ratio max/min | σ of log₂ |
|---|---|---|---|
| musical pulse | 69–235 BPM | 3.41 | 0.641 |
| estimator output | 89–172 BPM | 1.93 | 0.237 |

A contraction of 2.7× toward a geometric mean of 127.9 BPM, consistent with a
prior centred at 120 BPM. Spearman correlation between musical pulse and
reported tempo is ρ = 0.354 (p = 0.025): some signal survives, most does not.

The consequence for palo ordering:

| | ordering by median tempo |
|---|---|
| musical | bulerías (194) > alegrías (161) > soleá (77) > seguiriya (73) |
| estimator | alegrías (161) > soleá (130) > bulerías (126) > seguiriya (108) |

Alegrías is the only palo the estimator places correctly, and it is the only
one whose true pulse already lies near the prior's centre.

## 5. Limitations

**The reference tempi are expert ranges, not annotations.** The pulse values in
§3 come from performance-practice ranges per palo, not from beat annotation of
each recording. The analysis therefore establishes that the estimator's output
is incompatible with the known metrical behaviour of these palos; it does not
measure per-recording error. Converting this into a quantitative result
requires manual beat annotation on a subset, which is in progress.

**The sample is small.** Ten recordings per palo. The soleá/bulería inversion,
tested directly on the raw estimates, is not statistically significant
(Mann-Whitney p = 0.335). The claim rests on the systematic direction of the
corrections in §3 and on the compression in §4, not on a difference of medians.

**One estimator.** Only librosa's default configuration was examined. Whether
other implementations with different priors behave similarly is untested, and
is the obvious next check.

## 6. Implications

For the classifier, the practical conclusion is that reported BPM should not be
used as a primary rhythmic descriptor for flamenco. A cycle-period estimate,
measured by autocorrelation at long lags, where the internal irregularity of
the 3+3+2+2+2 grouping averages out, is both more robust and the musically
appropriate quantity, since flamenco is counted in compases rather than beats.

For a representation of the accent pattern, a 12-position energy vector
[E₁…E₁₂] over the normalised cycle is the natural descriptor. In its raw form
it requires knowing where the cycle begins, which is unresolved. Taking the
magnitude of its discrete Fourier transform, or its circular autocorrelation,
yields a rotation-invariant descriptor that encodes the accent pattern without
the phase anchor, and also makes the representation independent of
which convention an annotator uses to number the beats, a known source of
disagreement in the seguiriya.

More broadly: tempo estimators carry assumptions about metrical structure
inherited from the repertoire they were developed on. Where those assumptions
fail, the failure is not uniform noise but a structured distortion that can
invert the relations the analysis was meant to measure.

---

*Data: cante100 (corpusCOFLA), 40 recordings, four palos, ten each.
Sections 3 and 4 can be reproduced from `cante100_features_v3.csv` with
`docs/tempo_metrical_level.py`. The sub-bin interpolation and the synthetic
onset trains of section 2 are not yet in the repository.*
