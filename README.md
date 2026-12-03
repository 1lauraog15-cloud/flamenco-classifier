# flamenco-classifier

[![tests](https://github.com/1lauraog15-cloud/flamenco-classifier/actions/workflows/tests.yml/badge.svg)](https://github.com/1lauraog15-cloud/flamenco-classifier/actions/workflows/tests.yml)

Classification of flamenco *palos* from audio, with features based on flamenco theory: the Phrygian mode, the Andalusian cadence and the position of harmonic events within the 12-beat compás.

**Live app:** [flamenco-palo-classifier.streamlit.app](https://flamenco-palo-classifier.streamlit.app/)

---

## What it does

Given an audio file (MP3 or WAV), the model predicts one of four palos:

**soleares · seguiriyas · bulerías · alegrías**

The four are built on a 12-beat cycle and differ in mode, tempo, where the accents fall and where the cycle starts. Soleares and alegrías share the compás but not the mode; soleares, seguiriyas and bulerías share the Phrygian mode but not the rhythm. This makes it possible to ask which of these differences an audio model can capture.

The model works on the whole recording (voice and guitar together). A note-by-note analysis of the sung melody is a different and much larger problem.

---

## Features

| Musical concept | Feature |
|---|---|
| Phrygian mode / Andalusian cadence | `bII_energy`, `ratio_mayor_menor` |
| Mixolydian colour (alegrías, major mode) | `bVII_energy` |
| Harmonic degree at given positions of the 12-beat cycle | `freq_tonica_pos10`, `freq_bII_pos3` |
| Harmonic variety at the accented positions | `harmonic_entropy_mean` |
| Tempo | `tempo_bpm` |

Also included: chroma profile relative to the tonic (12 values), F0 (median, range and standard deviation, with `pyin`), MFCCs 1–13, spectral centroid, rolloff, zero-crossing rate and RMS. The model uses 47 features in total.

The positional features place each detected beat in the 12-beat cycle (`offset_beats=-2`, with the templates in `palo_templates.py`). This assumes that every recording starts on the same beat of the compás, which is not true: librosa's beat 0 has no relation to beat 1 of the flamenco count. Fixing this needs manual annotation (see below).

---

## Results

40 recordings from cante100, 10 per palo, 5-fold stratified cross-validation. Chance F1-macro is 0.25.

| Model | CV F1-macro | Std across folds |
|---|---|---|
| Random Forest, without positional features (44) | 0.662 | ±0.147 |
| **Random Forest, all 47 features (deployed)** | **0.645** | **±0.115** |
| Gradient Boosting | 0.61 | ±0.22 |
| SVM (RBF) | 0.58 | ±0.16 |

These numbers come from one split (seed 42). Repeating the cross-validation with 20 different splits gives a mean of **0.61** (range 0.49–0.68) for the deployed model. Keeping each singer inside one fold gives 0.63, so the score does not depend on the same voice being in training and test.

What the results show:

- **The positional features add nothing yet.** They rank 29th, 45th and 47th of 47 in importance, and adding them does not improve F1-macro. The model does not know where the cycle starts.
- **Four features do most of the work:** the three mode features and tempo reach 0.66 on their own. Without tempo, the mode features fall to 0.31.
- **Tempo matters, but it is measured at the wrong metrical level.** The automatic estimate is wrong in a way that is systematic by palo, so the model can still use it (see below).
- **The errors are rhythmic, not modal.** 72% of the errors are among soleares, seguiriyas and bulerías, which share the Phrygian mode and differ mainly in rhythm. Alegrías, which shares the compás of soleares but not its mode, is rarely confused with it. Soleares is the weakest class.

Predictions below 0.4 confidence are flagged as "uncertain" rather than forced into a class.

---

## Tempo estimation in flamenco

While building the classifier I found that standard tempo estimation does not just add noise on flamenco: it changes the order of the palos, and reports bulerías as slower than soleá. The estimate is pulled towards 120 BPM, and because the compás mixes groups of three and two beats (3+3+2+2+2), it often locks onto a pulse 3/2 or 2/3 of the real one. The working note is in [`docs/tempo_estimation_flamenco.md`](docs/tempo_estimation_flamenco.md). The protocol to test it on hand-annotated beats, fixed before annotation, is in [`annotations/ANNOTATION_PROTOCOL.md`](annotations/ANNOTATION_PROTOCOL.md).

---

## Files

| File | Description |
|---|---|
| `app.py` | Streamlit app: upload an audio file, get the predicted palo and the probabilities |
| `flamenco.py` | Feature extraction from audio, per track or in 30-second windows |
| `palo_templates.py` | Compás and harmony templates per palo (accents, cadences, typical degrees) |
| `positional_beat_prototype.py` | Prototype that places detected beats in the 12-beat cycle, used to design the positional features |
| `flamenco_classifier.ipynb` | Notebook: exploration, training, evaluation and windowed analysis |
| `flamenco_classifier_v3.joblib` | Trained pipeline (StandardScaler + Random Forest) |
| `cante100_features_v3.csv` | Extracted features for the 100 cante100 tracks (60 columns) |
| `docs/` | Working note on tempo estimation, and `tempo_metrical_level.py`, which reproduces its tables |
| `annotations/` | Beat and downbeat annotation protocol |
| `tests/` | Test suite (see below) |

---

## Data

[cante100](https://mtg.upf.edu/research/datasets/cante100) (Music Technology Group, Universitat Pompeu Fabra): 100 recordings of flamenco cante with guitar, from 10 palo families. The classifier uses the 40 recordings of the four target palos; the other 60 were used while designing the features. No audio is included in this repository.

---

## Local usage

```bash
pip install -r requirements.txt
```

Extract features from the audio (the audio folder is set in `flamenco.py`):
```bash
python flamenco.py              # one row per track
python flamenco.py --windowed   # one row per 30-second window
```

Run the app:
```bash
streamlit run app.py
```

---

## Tests

```bash
pip install -r requirements-dev.txt
pytest                    # full suite
pytest -m "not slow"      # skip the audio-processing test
```

The tests run on every push and pull request to `main`, on Python 3.11 and 3.12. They check:

- that file names are mapped to the right palo, including the spelling errors in the dataset (`buleria`, `buerias`, `malagenasgranainas`);
- the arithmetic of the positions in the 12-beat cycle, with synthetic sequences;
- the structure of the palo templates (required fields, accents between 1 and 12);
- that the saved model loads, has the four classes, and expects exactly the features that `flamenco.py` produces and the labels that `app.py` shows.

Model accuracy is not tested here; it is measured with cross-validation in the notebook.

---

## Author

Laura Ortega, pianist (classical and flamenco). Master's in flamenco performance (ESMUC).
