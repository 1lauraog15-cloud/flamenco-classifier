# flamenco-classifier

Automatic flamenco *palo* (style) classifier from audio, based on acoustic features with explicit musicological grounding (Phrygian mode, Andalusian cadence, position of the metric close within the 12-beat compás).

Built as a portfolio project during a transition from professional performer (classical and flamenco piano) to Data Science/ML, with a focus on computational Music Information Retrieval (MIR) research.

**Live app:** [web-production-aad2f.up.railway.app](https://web-production-aad2f.up.railway.app)

---

## What it does

Given an audio file (MP3/WAV), the model predicts which of these four palos it belongs to:

**soleares · seguiriyas · bulerías · alegrías**

These four were chosen because they share the 12-beat flamenco compás but differ in accentuation, mode, and the position of the metric close — allowing isolation of rhythmic-structural features specific to each, rather than relying only on timbre or global tempo.

Classification is based on guitar/compás rather than vocal melody: each palo's basic compás pattern is musicologically "immediately identifiable," while a melody-by-melody approach is PhD-level scope, not portfolio scope.

---

## Musicological grounding → features

| Musicological concept | Feature |
|---|---|
| Phrygian mode / Andalusian cadence | `bII_energy`, `ratio_mayor_menor` |
| Mixolydian mode (alegrías, major mode) | `bVII_energy` |
| Position of the metric close in the 12-beat cycle | `freq_tonica_pos10`, `freq_bII_pos3` |
| Harmonic tension by accent position | `harmonic_entropy_mean` |
| Rhythm / compás (proxy) | `tempo_bpm` — strongest single discriminating feature |

Also included: chroma profile relative to the tonic (12 dim), F0 (median, range, std via `pyin`), MFCCs 1–13, spectral centroid, rolloff, ZCR, RMS.

Positional features are computed over the 12-beat cycle (`offset_beats=-2`) using each palo's rhythmic template as reference (`palo_templates.py`). Librosa's beat 0 does not reliably align with the flamenco pulse 1, so the position of the first real accent requires manual annotation before template comparison is meaningful.

---

## Results

| Model | CV F1-macro | Std |
|---|---|---|
| Random Forest (v2 features) | 0.662 | ±0.147 |
| **Random Forest (v3, deployed)** | **0.645** | **±0.115** |
| Gradient Boosting | 0.61 | ±0.22 |
| SVM (RBF) | 0.58 | ±0.16 |

The deployed model uses v3 features (adding three positional beat-cycle features derived from the 12-beat compás). These do not improve mean F1-macro over v2, but reduce cross-validation variance (±0.115 vs ±0.147), suggesting mild regularisation rather than added discriminative power on their own. This is likely due to beat-tracking offset uncertainty and guitar/vocal chroma contamination — both discussed in the notebook (§4.4). Manual per-track beat annotation is a natural next step to properly test the positional hypothesis.

Random Forest outperforms Gradient Boosting and SVM regardless of feature set. Seguiriyas and bulerías are the best-classified palos; soleares is the weakest class (shares Phrygian mode with seguiriyas and 12-beat compás with bulerías/alegrías). Predictions below 0.4 confidence are flagged as "uncertain" rather than forced into a class.

---

## Files

| File | Description |
|---|---|
| `app.py` | Streamlit app — upload an audio file, get predicted palo + probabilities |
| `flamenco.py` | Feature extraction pipeline from raw audio |
| `palo_templates.py` | Rhythmic/harmonic templates per palo (compás, accents, harmony) |
| `positional_beat_prototype.py` | Beat-tracking prototype positioned within the 12-beat cycle |
| `flamenco_classifier.ipynb` | Development notebook: extraction → EDA → training → evaluation |
| `flamenco_classifier_v3.joblib` | Trained pipeline (StandardScaler + Random Forest) |
| `cante100_features_v3.csv` | Extracted features for the full corpus (100 tracks × 60 columns) — used during the exploratory phase |

---

## Datasets

- **TONAS** — a cappella cantes, used for the training set of the 4 target palos.
- **[cante100](https://mtg.upf.edu/research/datasets/cante100)** (Music Technology Group, UPF) — 100 recordings, 10 palo families. Used during the exploratory feature-design phase across the full corpus, before narrowing the problem to the 4 target palos; the included CSV reflects that initial exploration.

Only TONAS audio is kept locally for development; no audio is distributed in this repository (see `.gitignore`).

---

## Local usage

```bash
pip install -r requirements.txt
```

Extract features from your own audio:
```bash
python flamenco.py
```

Run the prediction app:
```bash
streamlit run app.py
```

---

## Author

Laura Ortega — professional pianist (classical and flamenco), transitioning to Data Science/AI. Master's in flamenco (ESMUC), Cambridge Data Science Career Accelerator.
