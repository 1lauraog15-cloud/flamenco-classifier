# Beat and downbeat annotation protocol: cante100 subset

**Purpose.** Produce per-recording ground truth for pulse rate and cycle phase,
so that automatic tempo estimates can be evaluated against measured values
rather than against expected ranges per palo.

**Annotator.** Laura Ortega, professional flamenco and classical pianist;
Máster en Interpretación Avanzada de Flamenco (Master's in Advanced Flamenco
Performance), ESMUC. Single annotator; self-consistency is
measured as described in §6.

**Status.** Protocol fixed before annotation begins. Any deviation is recorded
in `annotation_log.csv` rather than applied silently.

Sections 1–8 are as committed on 14 October 2026, before annotation began,
apart from punctuation changes on 3 December 2026 (see the history of this
file). Section 9 records the changes made during the
first pass.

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

- **beats**: every pulse of the compás within the annotated excerpt.
- **downbeats**: the position felt as the start of each 12-beat cycle.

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

Five of the 21 recordings, selected at random with a recorded seed, are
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

## 9. Changes made during the first pass (6–7 December 2026)

Sections 1–8 are left as fixed before annotation. The changes below were made
while annotating, for the reasons given, and apply to the whole first pass.
Per-recording details are in `annotation_log.csv`.

1. **Downbeats are snapped to the nearest beat** instead of being corrected
   visually against onsets (§4, step 5). Each downbeat is moved to the nearest
   instant of the beats layer by `clean_annotations.py`, so the two layers share
   one time grid. Downbeat phase is therefore measured relative to the beat grid,
   and carries the same tapping latency as the beats.
2. **Downbeat reference.** Soleares and alegrías: pulse 3 of the 12-beat cycle.
   Bulerías: pulse 6 of each group of six (counted 5–10, accents on 6 and 8),
   once per half-cycle rather than once per cycle, because melody and harmony do
   not align consistently with groups of twelve; the phase of the 12-beat cycle
   is left undetermined.
3. **Seguiriyas: downbeats only.** The singer lengthens notes at will and the
   guitar waits for the resolution before closing the compás, so the five
   supports cannot be tapped at regular intervals. Only the start of each cycle
   (pulse 8 of the 12-count) is tapped. Long cycles are stretched cycles, not
   missing taps. The pulse is derived from the base cycle (see the working note,
   §3).
4. **Excerpt start.** The excerpt begins at the first passage where the guitar
   keeps compás under the cante; guitar-only introductions are not used.
5. **Excerpt length.** Taps beyond 60 s from the first beat are discarded by the
   cleaning script.
6. **Tap corrections.** The keyboard sometimes registered taps late or not at
   all. Misregistered beats were corrected by hand in Sonic Visualiser during
   annotation. In the exported files, double taps (closer than 0.1 s) are
   removed, and a gap of about two beats (1.7–2.3 times the median interval) is
   treated as a missed tap and filled at its midpoint.
7. **Repeated passes.** Recordings 029, 032 and 038 were annotated again in full
   during the first pass, and the second version replaces the first. In 041, 042
   and 046 the downbeats layer was tapped again in a later session over the
   same excerpt, because the first export duplicated the beats layer. `raw/`
   holds the exports used, and the replaced passes of 032 and 038; the replaced
   pass of 029 and the duplicated downbeat exports of 041, 042 and 046 were
   overwritten and are not kept. `rebuild_annotations.py` lists which raw
   files and options produce each cleaned file.
8. **Track 027 is not annotated.** It was included only as the single example of
   *bulerías por soleá*, a possible fifth class; that class has been dropped.
   The study has 20 recordings, and the self-consistency check of §6 draws five
   of them (`second_pass.csv`).
9. **Labels.** Some recordings labelled *alegrías* in cante100 are other cantiñas
   (*mirabrás* among them). They share the compás and are annotated the same
   way; the labels are kept as in cante100.
10. **Exposure to first-pass values.** During cleaning, the annotator saw the
    tempo measured for each recording. The second pass takes place at least two
    weeks later, which is the protection §6 relies on.
11. **Second-pass draw.** The first draw (five of the 20 at random) contained
    no bulería and three recordings already annotated twice during the first
    pass. It was replaced, before the second pass began and without the
    annotator seeing it, by one recording per palo plus one drawn from the
    remaining fifteen (`draw_second_pass.py`, seed 20261207).
12. **Self-consistency measures.** For seguiriyas, which have no beats layer,
    tempo agreement (§6) is measured on the base cycle defined in the working
    note, §3, instead of the median inter-beat interval.
13. **Dispersion (§7).** The coefficient of variation of the inter-beat
    interval is reported for every recording with a beats layer
    (`analysis/tempo_vs_annotations.csv`). No threshold for flagging was fixed
    in advance, and none is applied; the values lie between 0.055 and 0.087.
