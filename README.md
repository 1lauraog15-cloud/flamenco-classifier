# flamenco-classifier

[![tests](https://github.com/1lauraog15-cloud/flamenco-classifier/actions/workflows/tests.yml/badge.svg)](https://github.com/1lauraog15-cloud/flamenco-classifier/actions/workflows/tests.yml)

This project classifies four flamenco *palos* (soleares, seguiriyas, bulerías, alegrías) from audio, and examines what the classifier relies on. Most of its accuracy comes from librosa's tempo estimate. To check that estimate, I annotated the pulse by hand in 20 recordings.

The estimate matches the annotated pulse in soleares and alegrías. In bulerías and seguiriyas it is about half of it, and that reverses the ordering of the palos by tempo.

The annotation results are preliminary until a self-consistency pass, due after 21 December 2026.

**Live app:** [flamenco-palo-classifier.streamlit.app](https://flamenco-palo-classifier.streamlit.app/)

---

## Tempo estimation in flamenco

Twenty recordings from cante100, five per palo, were annotated in Sonic Visualiser following a protocol committed before annotation began. In soleares, alegrías and bulerías every pulse was tapped; in seguiriyas, where the singer stretches the cycle, only the start of each cycle. The annotated pulse, at the level of the 12-pulse count, is compared with `tempo_bpm`, librosa's default estimate:

| palo | annotated pulse (BPM) | librosa estimate (BPM) | estimate / annotated |
|---|---|---|---|
| soleares | 117–144 | 117–144 | 0.984–1.032 |
| alegrías | 146–166 | 144–161 | 0.975–1.034 |
| seguiriyas | 162–217 | 89–112 | 0.517–0.588 |
| bulerías | 242–270 | 117–136 | 0.486–0.505 |

By median tempo, the annotations order the palos bulerías (247) > seguiriyas (207) > alegrías (156) > soleares (139). The estimates order them alegrías (161) > soleares (144) > bulerías (123) > seguiriyas (112).

- **Working note:** [`docs/tempo_estimation_flamenco.md`](docs/tempo_estimation_flamenco.md). It includes per-recording results, the revision of an earlier analysis made without annotations, and the limitations.
- **Annotations:** [`annotations/`](annotations/). The folder holds the raw exports, the protocol, a log of every correction, and the scripts that rebuild the cleaned files.

---

## The classifier

Given an audio file (MP3 or WAV), the model predicts one of the four palos. It works on the whole recording, voice and guitar together.

### Features

The model uses 47 features:

| Group | Features |
|---|---|
| Mode | `bII_energy`, `bVII_energy` (Phrygian second and Mixolydian seventh), `ratio_mayor_menor` (major over minor third) |
| Chroma relative to the tonic | `chroma_rel_0` … `chroma_rel_11` |
| Voice | `f0_median_hz` (pyin), `pct_voiced` |
| Timbre | means and standard deviations of MFCCs 1–13 |
| Tempo | `tempo_bpm` (librosa `beat_track`) |
| Position in the 12-beat cycle | `freq_tonica_pos10` (tonic at position 10), `freq_bII_pos3` (bII at position 3), `harmonic_entropy_mean` |

The tonic is taken as the pitch class with the highest mean chroma. `bII_energy` and `bVII_energy` are the same values as `chroma_rel_1` and `chroma_rel_10`, so the 47 columns hold 45 distinct features. Some names are in Spanish: *tónica* is the tonic, *mayor/menor* major/minor. The feature file has 60 columns. Columns not used by the model (F0 range and spread, spectral centroid and roll-off, zero-crossing rate, RMS) are kept for reference.

The positional features place each detected beat in the 12-beat cycle, counting from librosa's first beat (`offset_beats=-2`). That beat has no relation to beat 1 of the flamenco count, so these features are not aligned with the compás.

### Results

The data are the 40 cante100 recordings of the four palos, 10 per palo. Scores are F1-macro of a Random Forest with stratified 5-fold cross-validation, as mean and range over 20 different splits. Chance is 0.25.

| Features | F1-macro |
|---|---|
| **All 47 (deployed model)** | **0.605** (0.485–0.683) |
| All 47, folds grouped by singer | 0.625 (0.505–0.745) |
| `tempo_bpm` alone | 0.703 (0.643–0.747) |
| All 47 without `tempo_bpm` | 0.482 (0.377–0.585) |
| Mode features + `tempo_bpm` | 0.661 (0.598–0.698) |
| Mode features alone | 0.312 (0.263–0.370) |

On a single split (seed 42), the scores are:

| Model | F1-macro |
|---|---|
| Random Forest, 47 features | 0.645 ± 0.115 |
| Random Forest without the positional features | 0.662 ± 0.147 |
| Gradient Boosting | 0.610 ± 0.218 |
| SVM (RBF) | 0.580 ± 0.164 |

What the results show:

- **Tempo carries the model.** `tempo_bpm` alone scores higher than the 47 features together, and the mode features alone are close to chance. The tempo estimate returns the pulse for soleares and alegrías and about half of it for bulerías and seguiriyas (see above). The classifier therefore separates the palos by the metrical level the estimator chooses, more than by tempo or mode. It would be expected to fail on recordings whose pulse lies on the other side of the estimator's preferred range, such as a slow bulería.
- **The positional features add nothing.** They rank 29th, 45th and 47th of 47 in importance, and adding them does not raise F1-macro, because the model does not know where the cycle starts.
- **Errors fall among the Phrygian palos.** 72% of the errors are among soleares, seguiriyas and bulerías, against 50% if errors were spread evenly. Soleares is the weakest class.
- **Singers.** The 40 recordings come from 26 singers. Keeping each singer inside one fold does not lower the score.

Predictions below 0.4 confidence are flagged as uncertain.

### Limitations

- 40 labelled recordings.
- The labels are those of cante100:
  - some recordings labelled alegrías are other cantiñas (*mirabrás* among them);
  - recording 027, catalogued as *bulerías por soleá*, carries the label soleares.
- The guitar mixes with the voice in the harmonic features.

---

## Reproducing the results

Developed with Python 3.13; the tests run on 3.11, 3.12 and 3.13.

```bash
pip install -r requirements-dev.txt

python analysis/tempo_vs_annotations.py     # sections 3-4 of the working note
python analysis/tempo_metrical_level.py     # sections 2 and 5
python annotations/rebuild_annotations.py   # cleaned annotations from the raw exports
```

These scripts need only the files in the repository. In the notebook, sections 1–5 need only the repository files as well. Sections 6–7 need the cante100 audio, which is not distributed here: set `CANTE100_AUDIO` to its folder.

```bash
CANTE100_AUDIO=/path/to/audio python flamenco.py              # features, one row per recording
CANTE100_AUDIO=/path/to/audio python flamenco.py --windowed   # one row per 30-second window
streamlit run app.py
```

---

## Files

| File | Description |
|---|---|
| `flamenco.py` | Feature extraction, per recording or in 30-second windows |
| `palo_templates.py` | Compás and harmony templates per palo (reference data; the extractor uses the cycle length and accents of soleares) |
| `app.py` | Streamlit app: upload an audio file, get the predicted palo and the probabilities |
| `flamenco_classifier.ipynb` | Exploration, training, evaluation, feature subsets and windowed analysis |
| `flamenco_classifier_v3.joblib` | Trained pipeline (StandardScaler + Random Forest) |
| `cante100_features_v3.csv` | Features of the 100 cante100 recordings (60 columns) |
| `docs/tempo_estimation_flamenco.md` | Working note on tempo estimation |
| `analysis/` | Scripts that print every figure of the working note, and the per-recording comparison `tempo_vs_annotations.csv` |
| `annotations/` | Manual beat and downbeat annotations of 20 recordings: raw exports (`raw/`), cleaned files, protocol, log, cleaning and rebuild scripts, and the draw for the second pass |
| `tests/` | Test suite |

---

## Data and licence

[cante100](https://zenodo.org/record/1322542) (corpus COFLA): 100 recordings of flamenco cante, mostly with guitar (the tonás are unaccompanied), from 10 palo families. The classifier uses the 40 recordings of the four target palos. No audio is included in this repository. Please cite:

> N. Kroher, J. M. Díaz-Báñez, J. Mora and E. Gómez. Corpus COFLA: a research corpus for the computational study of flamenco music. *ACM Journal on Computing and Cultural Heritage*. [doi:10.1145/2875428](https://doi.org/10.1145/2875428)

The MIT licence ([`LICENSE`](LICENSE)) covers the code. It does not cover the files derived from cante100:

- `cante100_features_v3.csv`;
- `flamenco_classifier_v3.joblib`;
- `analysis/tempo_vs_annotations.csv`.

These files are shared for research only and remain subject to the cante100 conditions of use, which offer the datasets "for internal non-commercial use".

---

## Tests

```bash
pytest                    # full suite
pytest -m "not slow"      # skip the test that processes audio
```

The tests run on every push and pull request to `main`. They check:

- the mapping from file names to palos, including the spelling slips in the dataset (`buleria`, `buerias`, `malagenasgranainas`);
- the arithmetic of the positions in the 12-beat cycle, with synthetic sequences;
- the structure of the palo templates;
- that the saved model loads, has the four classes, and expects the features that `flamenco.py` produces and the labels that `app.py` shows;
- the annotation cleaning rules, and that the cleaned annotations are rebuilt exactly from the raw exports.

CI also reruns the tempo analysis and checks that its output is unchanged.

---

## Author

Laura Ortega, pianist (classical and flamenco). Máster en Interpretación Avanzada de Flamenco (Master's in Advanced Flamenco Performance), ESMUC.
