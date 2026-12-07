# Automatic tempo estimation and the pulse of four flamenco palos

**Laura Ortega**. Working note, October 2026; revised December 2026 with
manual annotations. The results in sections 3–5 are preliminary until the
self-consistency check described in §6 has been made.

## Summary

I annotated the pulse by hand in 20 recordings from cante100, five per palo,
and compared it with librosa's default tempo estimate (`tempo_bpm` in
`cante100_features_v3.csv`).

- In all ten soleares and alegrías the estimate agrees with the annotated
  pulse (ratio 0.975–1.034).
- In all five bulerías it is half the annotated pulse (0.486–0.505).
- In the seguiriyas the pulse is derived from the cycle duration (§3). Four of
  the five ratios are 3–10% above one half, and the fifth is nearest to two
  thirds (0.517–0.588).

The two palos with the fastest pulse are estimated at about half rate, and
this changes the ordering of the palos by median tempo:

- annotated: bulerías (247 BPM) > seguiriyas (207) > alegrías (156) > soleares (139);
- estimated: alegrías (161) > soleares (144) > bulerías (123) > seguiriyas (112).

The estimator uses a tempo prior centred on 120 BPM, which gives equal
weight to a pulse and its half at about 170 BPM. All recordings estimated at the
annotated level have a pulse below 166 BPM. All those estimated below it
(ratios 0.49–0.59) have a pulse above 183 BPM, with one exception (seguiriya
032, 162 BPM).
This is consistent with the prior deciding the metrical level, but it has not
been tested directly.

The October version of this note was written before any annotation. It
attributed the discrepancy mainly to factors of 3/2 and 2/3. That result came
from the reference tempo ranges it used, as §5 explains.

Separately, the estimate takes only 17 distinct values across the 100
recordings, because it is read off integer autocorrelation lags (§2).

## 1. Context

The question arose while building a four-palo audio classifier: soleares,
seguiriyas, bulerías and alegrías, with a Random Forest over 47 features (see
the README). The following figures are mean F1-macro over 20 different 5-fold
splits (notebook §5.3); chance is 0.25:

| features | F1-macro |
|---|---|
| `tempo_bpm` alone | 0.703 |
| all 47 | 0.605 |
| all 47 without `tempo_bpm` | 0.482 |

Most of what the classifier learns therefore comes from the tempo estimate.
That made it necessary to check what the estimate measures.

## 2. Quantisation to integer lags

Across the 100 cante100 recordings, `tempo_bpm` takes 17 distinct values.
Each one is exactly

    tempo = 60 · (sr / hop) / lag,    lag an integer,

with sr = 22050 and hop = 512, so the estimate is read off the integer lags
of the onset-envelope autocorrelation. The most frequent value, 143.6 BPM
(lag 18), is shared by 15 of the 100 recordings, 6 of them among the 40 of
the four target palos.

The distance to the next faster value is 4.7 BPM at 108 BPM, 6.8 BPM at
129 BPM and 10.8 BPM at 161 BPM. The residuals of up to 3.4% in soleares and
alegrías (§4) are of this size. Interpolating the autocorrelation between lags
would remove the grid. It is not pursued here, because the differences that
matter in §4 are factors of about two.

## 3. Manual annotation

I annotated twenty recordings in Sonic Visualiser, following a protocol
written and committed before annotation began
([`annotations/ANNOTATION_PROTOCOL.md`](../annotations/ANNOTATION_PROTOCOL.md)).
The sample was five recordings per palo, drawn at random within each palo
with a fixed seed. One continuous excerpt of 47–60 s was annotated per
recording, starting at the first passage where the guitar keeps compás under
the cante. The annotations hold 2,644 beats and 386 downbeats.

The pulse is measured at the level of the 12-pulse count, the level at which
the compás is counted in flamenco practice and the level of the reference
ranges in §5. This is a choice of reference. The half-rate level of bulerías
is an equally valid metrical level, and §4 asks which level the estimator
returns. The palos did not allow the same tapping procedure:

| palo | beats layer | downbeats layer | annotated pulse |
|---|---|---|---|
| soleares, alegrías | every pulse | pulse 3 of each cycle | 60 / median inter-beat interval |
| bulerías | every pulse | pulse 6 of each group of six | 60 / median inter-beat interval |
| seguiriyas | none | start of each cycle (pulse 8 of the 12-count) | 12 × 60 / base cycle |

**Bulerías.** The twelve pulses are felt as two groups of six. I counted each
group as pulses 5–10 of the 12-count, with accents on 6 and 8, and tapped the
downbeat on pulse 6, once per group. I did not tap once per 12-beat cycle,
because melody and harmony do not consistently align with groups of twelve.
The tempo is unaffected, but the phase of the 12-beat cycle is left
undetermined.

**Seguiriyas.** The five uneven supports (2+2+3+3+2) could not be tapped
reliably, because the singer lengthens notes at will. The guitar waits for the
resolution before closing the compás, so each phrase has its own duration.
Only the start of each cycle was tapped.

- Most cycles last 3–5 s; some are stretched to between 5.9 and 16 s.
- The pulse is therefore taken from the base cycle, the median of the cycles
  that are not stretched.
- A cycle counts as stretched when it lasts more than 1.3 times the 25th
  percentile of the cycles in that recording. Between 7% and 40% of cycles are
  stretched, depending on the recording.
- Twelve pulses per base cycle is a 12-pulse equivalent that makes the
  seguiriya comparable with the other palos. It is not a tapped pulse.

**Steadiness.** In the fifteen recordings with a beats layer, the coefficient
of variation of the inter-beat interval lies between 0.055 and 0.087.

The raw exports, the cleaning script, the command used for each recording and
a log of every correction are in [`annotations/`](../annotations/).

## 4. Estimator against annotation

| palo | annotated pulse (BPM) | librosa estimate (BPM) | estimate / annotated |
|---|---|---|---|
| soleares | 117–144 | 117–144 | 0.984–1.032 |
| alegrías | 146–166 | 144–161 | 0.975–1.034 |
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

**Soleares and alegrías.** All ten estimates lie within 3.4% of the annotated
pulse, a residual of the size of the lag grid of §2.

**Bulerías.** All five estimates are half the annotated pulse to within 2.8%.
The estimator returns the level of every second pulse.

**Seguiriyas.** Four of the five ratios are nearest to 1/2, between 3% and 10%
above it. The fifth, 038, is nearest to 2/3 (11.8% below it); it is also the
recording with the most stretched cycles (4 of 10). The consistent residual
above 1/2 has not been explained.

**Spread.**

| | range | max/min | σ of log₂ tempo | geometric mean |
|---|---|---|---|---|
| annotated pulse | 117–270 BPM | 2.30 | 0.364 | 178.7 BPM |
| estimate | 89–161 BPM | 1.81 | 0.223 | 129.2 BPM |

The estimates are 1.63 times less spread than the annotated pulse on a log
scale, and lie lower. Across the 20 recordings, the Spearman correlation
between annotated pulse and estimate is ρ = −0.30 (p = 0.20). The estimate
does not preserve the ranking of the recordings by pulse.

**Ordering.**

| | ordering by median tempo |
|---|---|
| annotated | bulerías (247) > seguiriyas (207) > alegrías (156) > soleares (139) |
| estimate | alegrías (161) > soleares (144) > bulerías (123) > seguiriyas (112) |

In the annotations, every bulería is faster than every soleá: Mann-Whitney
U = 25, exact two-sided p = 0.008, the smallest p possible with five against
five. In the estimates the two palos overlap (U = 7.5, exact p = 0.35).

## 5. Revision of the October analysis

The first version of this note had no annotations. For each of the 40
recordings, it searched for the multiple of the estimate (×1, ×2, ×1/2, ×3/2,
×2/3, ×3, ×1/3) that fell inside a reference pulse range for the palo. When
several fitted, it took the multiple closest to the centre of the range.
Rerun with the ranges below, the method gives:

| palo | reference range (BPM) | range-based correction (40 recordings) | correction given by the annotation (20) |
|---|---|---|---|
| soleares | 70–120 | ×2/3 (9), ×1 (1) | ×1 (5) |
| alegrías | 130–170 | ×1 (9), none fits (1) | ×1 (5) |
| seguiriyas | 130–190 | ×3/2 (8), ×2 (2) | ×2 (4), ×3/2 (1) |
| bulerías | 180–240 | ×3/2 (7), ×2 (3) | ×2 (5) |

A correction is the factor that takes the estimate to the pulse, the inverse
of the ratios in §4.

The method agrees with the annotations on alegrías only. The annotated pulse
lies above the reference range in the other three palos:

| palo | annotated pulse (BPM) | reference range (BPM) |
|---|---|---|
| soleares | 117–144 | 70–120 |
| seguiriyas | 162–217 | 130–190 |
| bulerías | 242–270 | 180–240 |

Alegrías, at 146–166, fall inside 130–170.

The three palos fail as follows:

- **Bulerías.** The correction ×2 takes the estimates to 235–272 BPM. This
  stays inside the range only for the three recordings estimated at 117.5 BPM.
  For the other seven, ×3/2 is the only factor that fits. Every bulería fits
  exactly one factor, so the rule for ties plays no part.
- **Seguiriyas.** Eight of the ten recordings likewise fit a single factor.
- **Soleares.** Nine of the ten estimates are above 120 BPM, and ×2/3 is the
  only way to reach the range.

The factors of 3/2 and 2/3 in the October version therefore follow from the
reference ranges. They were a reasonable hypothesis, since the 3+3+2+2+2
grouping does produce periodicities in a ratio of 3/2. On these recordings,
however, the estimator does not return them.

The October version also used a seguiriya range of 60–100 BPM. That range
corresponds to the rate of the five supports of the cycle (five supports per
base cycle of 3–5 s), not to the twelve pulses. It therefore compared the
estimate with a different metrical level from the other palos. The range used
here, 130–190, is at the level of the twelve pulses.

The reference ranges are approximate values from flamenco teaching practice,
and are used here only to explain the October result. Why the annotated pulse
of these recordings lies above them has not been established.

## 6. Limitations

**Preliminary results.** The protocol requires a self-consistency check, and
it has not yet been made. Five recordings, one per palo plus one drawn from
the rest, are to be annotated again without access to the first pass, no
earlier than 21 December 2026
([`annotations/second_pass.csv`](../annotations/second_pass.csv)). Its
results will be reported with every figure above.

**One annotator.** All annotations are mine, so inter-annotator agreement is
not available.

**The annotator was not blind.** I knew the palo of each recording and had
seen the automatic estimates while writing the October version. I also saw the
pulse measured for each recording during cleaning. The second pass relies on
the time elapsed since the first.

**Five recordings per palo.** This is enough to show a systematic effect of
this size, but not enough for per-palo statistics with narrow intervals.

**Annotation procedure.** The keyboard sometimes registered taps late or not
at all. I corrected misregistered beats by hand during annotation. The cleaning
script interpolated four missed beats in the bulerías. Each case is recorded
in the log. The protocol records the changes made to the procedure during
annotation:

- downbeats snapped to the nearest beat;
- the seguiriya and bulería downbeat conventions;
- excerpts starting at the entry of the cante.

**Seguiriya pulse.** It is derived from cycle durations by convention (§3),
and depends on the threshold that separates stretched cycles.

**Excerpts, not recordings.** The annotated pulse describes a passage of
47–60 s. The estimate is computed on the whole recording.

**One estimator.** Only librosa's default configuration was examined, and the
librosa version used to compute `tempo_bpm` was not recorded, since the
feature file predates the pinned requirements. Whether estimators with
different priors behave in the same way is untested.

**Labels.** The palo labels are those of cante100.

- Some recordings labelled alegrías are other cantiñas, *mirabrás* among them.
  They share the compás and were annotated in the same way.
- Recording 027, catalogued in cante100 as *bulerías por soleá*, carries the
  label soleares in the feature file. It is one of the ten soleares in §5. It
  was not annotated.

## 7. Implications

For the classifier, `tempo_bpm` is informative because the estimator returns a
different metrical level for different palos. For soleares and alegrías it
returns the pulse, and for bulerías and seguiriyas about half of it. The
feature therefore separates the palos through the level the estimator chooses
more than through the tempo itself. It would be expected to behave differently
on recordings whose pulse lies on the other side of about 170 BPM, such as a
slow bulería or a fast soleá.

Two descriptors could replace it.

- **The period of the cycle.** It could be estimated instead of the beat, by
  autocorrelation at lags of several seconds, where the irregular 3+3+2+2+2
  grouping averages out. This may be more robust; it is untested. In the
  seguiriya the cycle itself is stretched, so a single period would describe
  the base cycle but not its stretching.
- **A 12-position energy vector** over the normalised cycle. It describes the
  accent pattern, but requires knowing where the cycle begins. Its discrete
  Fourier transform magnitude, or its circular autocorrelation, does not
  depend on that phase.

The next steps are:

1. the self-consistency pass;
2. a second estimator with a different prior;
3. the cycle-period estimate.

---

*Data: cante100 (Kroher, Díaz-Báñez, Mora and Gómez, Corpus COFLA,
[doi:10.1145/2875428](https://doi.org/10.1145/2875428)). The figures in
sections 2 and 5 are printed by `analysis/tempo_metrical_level.py`. Those in
sections 3 and 4 are printed by `analysis/tempo_vs_annotations.py`, which also
writes `analysis/tempo_vs_annotations.csv`. `annotations/rebuild_annotations.py`
regenerates the cleaned annotations from the raw exports.*
