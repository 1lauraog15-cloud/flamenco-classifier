# Tempo priors invert the metrical ordering of flamenco palos

**Laura Ortega**, working note, October 2026; revised December 2026 with manual
beat annotations

## Summary

Standard automatic tempo estimation, applied to flamenco cante, does not merely
add noise to the tempo of each recording: it reorders the palos with respect to
one another. On 20 recordings from cante100, five per palo, annotated by hand
beat by beat, the annotated pulse ranks the palos bulerías (247 BPM) >
seguiriyas (207) > alegrías (156) > soleares (139). Librosa's estimate ranks
them alegrías (161) > soleares (144) > bulerías (123) > seguiriyas (112).

The error is not spread across the palos. The estimate matches the annotated
pulse in all ten recordings of soleares and alegrías, within 3.4%. It is
almost exactly half the annotated pulse in all five bulerías (ratio
0.486–0.505), and close to half in the seguiriyas (0.517–0.588). The
estimator is right for the two palos whose pulse lies between 117 and 166 BPM,
and counts one pulse in two in bulerías, whose pulse lies at 242–270 BPM: the
halved value, around 125, is the one a prior centred on 120 BPM favours. The
seguiriyas, whose cycle is neither isochronous nor constant, also come out
close to half.

The first version of this note (October 2026) reached the inversion from
expected tempo ranges per palo, before any annotation, and attributed it mainly
to errors of 3/2 and 2/3. The annotations confirm the inversion and do not
confirm the ternary errors: §5 explains why the range-based method produced
them.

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
about the ordering of the palos. The comparisons below use the default
estimate (`tempo_bpm` in `cante100_features_v3.csv`).

## 3. Manual annotation

Twenty recordings were annotated in Sonic Visualiser following a protocol fixed
before annotation began ([`annotations/ANNOTATION_PROTOCOL.md`](../annotations/ANNOTATION_PROTOCOL.md)):
five per palo, drawn at random within each palo with a fixed seed. One
continuous excerpt of 47–60 s was annotated per recording, starting at the
first passage where the guitar keeps compás under the cante. The annotation
holds 2,644 beats and 386 downbeats.

The pulse is measured at the level of the 12-beat compás, twelve pulses per
cycle, in every palo. The palos did not allow the same tapping procedure, and
the differences are part of the result:

| palo | beats layer | downbeats layer | annotated pulse |
|---|---|---|---|
| soleares, alegrías | every pulse | pulse 3 of each cycle | 60 / median inter-beat interval |
| bulerías | every pulse | pulse 6 of each group of six | 60 / median inter-beat interval |
| seguiriyas | none | start of each cycle (pulse 8 of the 12-count) | 12 × 60 / base cycle |

**Bulerías.** The downbeat was tapped once per group of six rather than once
per 12-beat cycle, because melody and harmony do not consistently align with
groups of twelve. The tempo is unaffected; the phase of the 12-beat cycle is
left undetermined.

**Seguiriyas.** The five uneven supports (2+2+3+3+2) could not be tapped
reliably. The singer lengthens notes at will and the guitar waits for the
resolution before closing the compás, so each phrase has its own duration.
Only the start of each cycle was tapped. Most cycles last 3–5 s; some are
stretched to between 5.9 and 16 s. The pulse is therefore taken from the base cycle: the
median of the cycles that are not stretched, a cycle counting as stretched when
it lasts more than 1.3 times the 25th percentile of the cycles in that
recording. Between 7% and 40% of cycles are stretched, depending on the
recording. Twelve pulses per base cycle is a convention that makes the
seguiriya comparable with the other palos, not a pulse that was tapped.

The raw exports, the cleaning script, and a log with every correction applied
to each recording are in [`annotations/`](../annotations/).

## 4. Estimator against annotation

| palo | annotated pulse (BPM) | librosa estimate (BPM) | estimate / annotated |
|---|---|---|---|
| soleares | 117–144 | 117–144 | 0.984–1.032 |
| alegrías | 146–166 | 144–162 | 0.975–1.034 |
| seguiriyas | 162–217 | 89–112 | 0.517–0.588 |
| bulerías | 242–270 | 117–136 | 0.486–0.505 |

Per recording:

| track | palo | annotated | estimate | ratio |
|---|---|---|---|---|
| 021 | soleares | 139.1 | 143.6 | 1.032 |
| 022 | soleares | 125.0 | 123.0 | 0.984 |
| 026 | soleares | 117.2 | 117.5 | 1.002 |
| 028 | soleares | 144.2 | 143.6 | 0.996 |
| 029 | soleares | 140.1 | 143.6 | 1.025 |
| 031 | seguiriyas | 213.5 | 112.3 | 0.526 |
| 032 | seguiriyas | 161.9 | 89.1 | 0.550 |
| 036 | seguiriyas | 207.2 | 112.3 | 0.542 |
| 038 | seguiriyas | 183.1 | 107.7 | 0.588 |
| 039 | seguiriyas | 217.4 | 112.3 | 0.517 |
| 041 | alegrías | 145.8 | 143.6 | 0.984 |
| 042 | alegrías | 156.2 | 161.5 | 1.034 |
| 046 | alegrías | 155.5 | 152.0 | 0.978 |
| 048 | alegrías | 165.6 | 161.5 | 0.975 |
| 049 | alegrías | 157.5 | 161.5 | 1.025 |
| 051 | bulerías | 241.6 | 117.5 | 0.486 |
| 052 | bulerías | 247.0 | 123.0 | 0.498 |
| 056 | bulerías | 269.6 | 136.0 | 0.504 |
| 058 | bulerías | 255.8 | 129.2 | 0.505 |
| 059 | bulerías | 247.0 | 123.0 | 0.498 |

**Soleares and alegrías: correct.** All ten estimates lie within 3.4% of the
annotated pulse. Part of that residual is the lag quantisation of §2.

**Bulerías: an octave below.** All five estimates are half the annotated pulse
to within 2.8%. The estimator counts one pulse in two.

**Seguiriyas: close to an octave below.** Four of five ratios are nearest to
1/2, between 3% and 10% above it. The fifth, 038, falls between 1/2 and 2/3
(nearest 2/3, at −11.8%); it is also the recording with the most stretched
cycles (40%). The consistent residual above 1/2 has not been explained.

**Compression.**

| | range | ratio max/min | σ of log₂ |
|---|---|---|---|
| annotated pulse | 117–270 BPM | 2.30 | 0.364 |
| estimator output | 89–162 BPM | 1.81 | 0.223 |

A contraction of 1.6× toward a geometric mean of 129.2 BPM (annotated: 178.7).
Across the 20 recordings, the Spearman correlation between annotated pulse and
estimate is ρ = −0.30 (p = 0.20): once the octave errors are included, no
positive relation between the two survives.

**Ordering.**

| | ordering by median tempo |
|---|---|
| annotated | bulerías (247) > seguiriyas (207) > alegrías (156) > soleares (139) |
| estimator | alegrías (161) > soleares (144) > bulerías (123) > seguiriyas (112) |

The two palos with the fastest pulse come out as the two slowest. On the
annotations, bulerías are faster than soleares in every recording
(Mann-Whitney p = 0.012); on the estimates, the difference between the two is
not significant (p = 0.33).

## 5. Revision of the October analysis

The first version of this note had no annotations. It took the estimate of each
of the 40 recordings and searched for the multiple (×1, ×2, ×1/2, ×3/2, ×2/3,
×3, ×1/3) that brought it inside an expected pulse range for its palo, taking
the multiple closest to the centre of the range when several fitted. Rerun with
the reference ranges listed below, the method gives:

| palo | reference range (BPM) | range-based correction (40 recordings) | correction measured against annotation (20) |
|---|---|---|---|
| soleares | 70–120 | ×2/3 (9), ×1 (1) | ×1 (5) |
| alegrías | 130–170 | ×1 (9), none fits (1) | ×1 (5) |
| seguiriyas | 130–190 | ×3/2 (8), ×2 (2) | ×2 (4), ×3/2 (1) |
| bulerías | 180–240 | ×3/2 (7), ×2 (3) | ×2 (5) |

The method agrees with the annotations only on alegrías. Two things go wrong.

**The choice between ×2 and ×3/2 is made by the tie-break, not by the music.**
A bulería estimated at about 125 BPM gives 188 at ×3/2 and 250 at ×2; both
fall inside 180–240+, and the rule picks whichever is nearer the centre. The
range cannot separate the two factors, and the annotations settle it in favour
of ×2. The October conclusion that the dominant errors were 3/2 and 2/3, rather
than octave errors, came from this rule. The ternary hypothesis was reasonable:
the 3+3+2+2+2 grouping does create periodicities in a 3/2 ratio, and §2 shows
the estimator falling onto one of them when the prior is removed. With the
prior in place, on these recordings, it does not.

**The annotated soleares are faster than the reference range.** The five
annotated soleares run at 117–144 BPM, against a reference range of 70–120 and
a typical tempo of 90–100. Librosa's estimate agrees with the annotation in all
five, so the discrepancy is between these recordings and the reference range,
not between the two measurements. Only two of the ten soleares' estimates fall
inside 70–120, and the centre rule sends even the one at 117 BPM to ×2/3. Why
these recordings sit above the reference has not been established; the
reference ranges describe the palo in general practice, while cante100 is a
particular corpus.

The October version also used a seguiriya range of 60–100 BPM, which
corresponds to the rate of the five supports of the cycle rather than the
twelve pulses (five supports per base cycle of 3–5 s), and so compared
the estimate with a different metrical level from the other palos. The range
used here, 130–190, is at the level of the twelve pulses.

The reference ranges are those used in flamenco teaching practice. They are
approximate and serve here only as context; the conclusions of this note rest
on the annotations.

## 6. Limitations

**One annotator.** All annotations are mine. Intra-annotator consistency will
be measured on five recordings, drawn at random with a recorded seed and
re-annotated without access to the first pass, no earlier than 21 December
2026 ([`annotations/second_pass.csv`](../annotations/second_pass.csv)).
Inter-annotator agreement is not available.

**Five recordings per palo.** Enough to show a systematic effect of this size;
not enough for per-palo statistics with narrow intervals.

**Annotation procedure.** The keyboard sometimes registered taps late or not at
all. Misregistered beats were corrected by hand during annotation, and four
missed beats in the bulerías were interpolated by the cleaning script. Each case
is recorded in the log. The changes to the procedure made during annotation
(downbeats snapped to the nearest beat, the seguiriya and bulería downbeat
conventions, excerpts starting at the entry of the cante) are recorded in the
protocol.

**Seguiriya pulse.** Derived from cycle durations by convention (§3), and
sensitive to the threshold that separates stretched cycles.

**Excerpts, not recordings.** The annotated pulse describes a stable passage
of 47–60 s, while the estimate is computed on the whole recording.

**One estimator.** Only librosa's default configuration was examined. Whether
other implementations with different priors behave similarly is untested, and
is the obvious next check.

**Labels.** The palo labels are cante100's. Some recordings labelled alegrías
are other cantiñas (mirabrás among them); this does not change their compás or
the annotation procedure, but the class is broader than its name.

## 7. Implications

For the classifier, the practical conclusion is that reported BPM should not be
used as a primary rhythmic descriptor for flamenco. Its value for the model
comes from being wrong in a way that is consistent within each palo: correct for
soleares and alegrías, halved for bulerías and seguiriyas. That is information
about the palo, not a measurement of tempo, and it would not survive a corpus
where the same palo is performed at different tempi. A cycle-period estimate,
measured by autocorrelation at long lags, where the internal irregularity of
the 3+3+2+2+2 grouping averages out, is both more robust and the musically
appropriate quantity, since flamenco is counted in compases rather than beats.
The seguiriya annotations add a caution: there, the cycle itself is not
constant, and a single period describes the base cycle but not its stretching.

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

*Data: cante100 (corpusCOFLA). Section 2 and the range-based table of section 5
are reproduced from `cante100_features_v3.csv` with
`docs/tempo_metrical_level.py` (40 recordings). Sections 4 and 5 against the
annotations are reproduced with `docs/tempo_vs_annotations.py` (20 recordings),
which writes `docs/tempo_vs_annotations.csv`. The sub-bin interpolation and the
synthetic onset trains of section 2 are not yet in the repository.*
