"""Paths and constants shared by the analysis scripts."""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
FEATURES_CSV = REPO_ROOT / "cante100_features_v3.csv"
ANN_DIR = REPO_ROOT / "annotations"

PULSES_PER_CYCLE = 12

# Metrical factors relating an estimate to a reference pulse.
FACTORS = {"x1": 1, "x2": 2, "x1/2": 1 / 2, "x3/2": 3 / 2, "x2/3": 2 / 3,
           "x3": 3, "x1/3": 1 / 3}

# librosa defaults used when tempo_bpm was extracted.
SR = 22050
HOP = 512
