# Beat and downbeat annotation protocol — cante100 subset

**Purpose.** Produce per-recording ground truth for pulse rate and cycle phase,
so that automatic tempo estimates can be evaluated against measured values
rather than against expected ranges per palo.

**Annotator.** Laura Ortega — professional flamenco and classical pianist,
MA Advanced Flamenco Studies (ESMUC). Single annotator; self-consistency is
measured as described in §6.

**Status.** Protocol fixed before annotation begins. Any deviation is recorded
in `annotation_log.csv` rather than applied silently.

---

## 1. Corpus and sampling

Source: cante100 (corpusCOFLA), the 40 recordings belonging to the four target
palos (10 per palo).

Sample: 5 recordings per palo, drawn at random without replacement using
`pandas.DataFrame.sample(5, random_state=42)` on each palo group, giving a
reproducible stratified sample of 20. One additional recording (track 027,
Manuel Soto, catalogued by cante100 as *bulerías por soleá*) is annotated
outside the random sample as the single available instance of a fifth class
under consideration.

| palo | track IDs |
|---|---|
| soleares | 021, 022, 026, 028, 029 |
| seguiriyas | 031, 032, 036, 038, 039 |
| bulerías | 051, 052, 056, 058, 059 |
| alegrías | 041, 042, 046, 048, 049 |
| bulerías por soleá (extra) | 027 |

The sample is random rather than selected, so that no recording enters or
leaves the set because of how its automatic estimate behaved.

## 2. What is annotated

Two layers per recording:

- **beats** — every pulse of the compás within the annotated excerpt.
- **downbeats** — the position felt as the start of each 12-beat cycle.

The two are annotated in the same session, on the same excerpt, as separate
Time Instants layers.

The beat layer supports the tempo measurement. The downbeat layer supports
cycle-phase work (normalised 12-position accent descriptors) and is recorded
now because the marginal cost during the same listening pass is near zero.

## 3. Excerpt selection

The full recording is **not** annotated. One continuous excerpt of 30–60
seconds is annotated per recording, chosen by these rules, in order:

1. The guitar is marking compás throughout the excerpt.
2. The excerpt contains at least 20 complete cycles where the palo's tempo
   allows it; otherwise as many as 60 seconds permit.
3. Sections in free rhythm (unaccompanied *salida*, *ayeos*, rubato cadences)
   are excluded.
4. Where several passages qualify, the earliest is taken, to avoid selecting
   on perceived regularity.

Excerpt start and end are recorded in `annotation_log.csv`. Where no qualifying
excerpt of 30 seconds exists, the recording is logged as *not annotatable* with
the reason, and is excluded from the analysis rather than annotated on a
shorter or lower-quality passage.

## 4. Procedure (Sonic Visualiser)

1. `File > Open` the audio.
2. `Layer > Add New Time Instants Layer`. Rename it `beats`.
3. Play from the excerpt start. Press **Enter** on each pulse.
   Playback speed may be reduced (the control preserves pitch) where the
   tempo makes real-time tapping unreliable; the reduction factor is logged.
4. Add a second Time Instants layer, `downbeats`. Replay the same excerpt and
   mark only the first beat of each cycle.
5. Review both layers against the spectrogram and adjust any instant that is
   visibly misaligned with an onset.
6. `File > Export Annotation Layer` for each layer separately.

**On tapping latency.** Reaction latency is approximately constant within a
pass, and a constant offset cancels in the inter-onset intervals from which
tempo is derived. It does not cancel in cycle phase, which is why step 5
exists: downbeat positions are corrected visually against onsets, beat
positions are not.

## 5. File naming and format

Exported as CSV (time in seconds, one instant per row), named:

    <trackid>_<Artist>_<Palo>_beats.csv
    <trackid>_<Artist>_<Palo>_downbeats.csv

matching the audio filename stem, e.g.

    021_JuanTalega_Soleares_beats.csv
    021_JuanTalega_Soleares_downbeats.csv

Stored in `annotations/` in the `flamenco-classifier` repository. The exported
CSVs are the record; Sonic Visualiser session files are not relied upon.

`annotation_log.csv` records, per recording: track ID, excerpt start, excerpt
end, playback speed used, number of beats, number of downbeats, date of pass,
and free-text notes (tempo drift, ambiguous passages, anything that made the
decision non-obvious).

## 6. Self-consistency

Five of the 21 recordings — selected at random with a recorded seed — are
annotated a second time, no sooner than two weeks after the first pass and
without consulting it. The two passes are compared on:

- median inter-beat interval (tempo agreement),
- downbeat phase, as the offset between the two passes modulo the cycle
  period.

Both figures are reported alongside any result derived from the annotations.
A single annotator cannot establish inter-annotator agreement; this measures
intra-annotator consistency only, and is reported as such.

## 7. Derived quantities

From `beats`: median inter-beat interval → pulse in BPM. The median rather than
the mean, so that a single mistimed tap does not move the estimate.
Inter-beat interval dispersion is retained as a measure of how steady the
excerpt is, and recordings whose dispersion is high are flagged rather than
dropped.

From `downbeats`: cycle period, and phase of the cycle relative to the beat
grid.

These become the reference against which automatic estimates are evaluated:
error in BPM, and the distribution of metrical-level factors (×1, ×2, ×1/2,
×3/2, ×2/3) relating estimate to measured pulse.

## 8. Known limitations

- **One annotator.** Intra-annotator consistency is measured; inter-annotator
  agreement is not available. A second annotator on a subset would strengthen
  any published result.
- **The annotator is not blind** to the palo labels or to the automatic
  estimates examined earlier. Risk of anchoring is real. Mitigation: the
  automatic estimates are not consulted during annotation, and the excerpt
  selection rules in §3 are fixed in advance.
- **Excerpts, not recordings.** Tempo is measured on a stable passage, so
  these values characterise that passage and not any tempo drift across the
  whole performance.
- **Twenty-one recordings.** Sufficient to quantify a systematic effect,
  insufficient for per-palo statistics with narrow confidence intervals.
