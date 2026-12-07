"""The saved model: it loads, has the four classes, and matches the extractor and the app.

Model accuracy is measured in the notebook with cross-validation, not here.
"""

import ast
import os
import re
import warnings

import joblib
import numpy as np
import pandas as pd
import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(REPO_ROOT, "flamenco_classifier_v3.joblib")
APP_PATH = os.path.join(REPO_ROOT, "app.py")

CLASSES = {"alegrias", "bulerias", "seguiriyas", "soleares"}


@pytest.fixture(scope="module")
def model():
    with warnings.catch_warnings():
        # A scikit-learn version mismatch is checked separately in CI.
        warnings.simplefilter("ignore")
        return joblib.load(MODEL_PATH)


@pytest.fixture(scope="module")
def app_source():
    with open(APP_PATH, encoding="utf-8") as fh:
        return fh.read()


@pytest.fixture(scope="module")
def app_constants(app_source):
    """Literal assignments at the top level of app.py, read without running Streamlit."""
    constants = {}
    for node in ast.parse(app_source).body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    try:
                        constants[target.id] = ast.literal_eval(node.value)
                    except ValueError:
                        pass
    return constants


def test_structure(model):
    assert set(model) >= {"pipeline", "feature_cols"}


def test_four_classes(model):
    assert set(model["pipeline"].classes_) == CLASSES


def test_pipeline_steps(model):
    # The scaler has no effect on a Random Forest; it is kept so that the
    # pipeline is the same as for the SVM compared in the notebook.
    steps = [name for name, _ in model["pipeline"].steps]
    assert steps == ["scaler", "rf"]


def test_47_distinct_features(model):
    cols = model["feature_cols"]
    assert len(cols) == 47
    assert len(set(cols)) == len(cols)


def test_predict_proba_is_a_distribution(model):
    cols = model["feature_cols"]
    X = pd.DataFrame(np.random.default_rng(0).normal(size=(3, len(cols))), columns=cols)
    proba = model["pipeline"].predict_proba(X)
    assert proba.shape == (3, 4)
    assert np.allclose(proba.sum(axis=1), 1.0)


def test_predict_agrees_with_predict_proba(model):
    pipeline = model["pipeline"]
    cols = model["feature_cols"]
    X = pd.DataFrame(np.random.default_rng(1).normal(size=(5, len(cols))), columns=cols)
    expected = pipeline.classes_[np.argmax(pipeline.predict_proba(X), axis=1)]
    assert list(pipeline.predict(X)) == list(expected)


def test_app_selects_columns_by_name(app_source):
    assert "[feature_cols]" in app_source


def test_app_has_a_label_for_each_class(model, app_constants):
    assert set(app_constants["PALO_LABELS"]) == set(model["pipeline"].classes_)


def test_app_loads_the_versioned_model(app_source):
    assert os.path.basename(MODEL_PATH) in app_source


def test_confidence_threshold_above_chance(app_constants):
    assert 0.25 < app_constants["CONFIDENCE_THRESHOLD"] < 1.0


def test_readme_states_the_number_of_features(model):
    with open(os.path.join(REPO_ROOT, "README.md"), encoding="utf-8") as fh:
        readme = fh.read()
    n = len(model["feature_cols"])
    assert re.search(rf"\b{n} features\b", readme)


@pytest.mark.slow
def test_extract_features_gives_every_model_column(model, tmp_path):
    """Synthetic audio -> features -> prediction, as in the app."""
    soundfile = pytest.importorskip("soundfile")
    from flamenco import extract_features

    sr, dur = 22050, 4.0
    t = np.linspace(0, dur, int(sr * dur), endpoint=False)
    # A tone with vibrato, so that pyin finds voiced frames, plus periodic
    # clicks, so that the beat tracker returns beats.
    signal = 0.5 * np.sin(2 * np.pi * (220 + 4 * np.sin(2 * np.pi * 5 * t)) * t)
    signal += 0.3 * (np.sin(2 * np.pi * 2.0 * t) > 0.98) * np.sin(2 * np.pi * 1200 * t)
    path = tmp_path / "synthetic.wav"
    soundfile.write(path, signal.astype(np.float32), sr)

    feats = extract_features(str(path))
    missing = set(model["feature_cols"]) - set(feats)
    assert not missing, sorted(missing)

    X = pd.DataFrame([feats])[model["feature_cols"]]
    assert X.notna().all(axis=None)
    proba = model["pipeline"].predict_proba(X)[0]
    assert np.isclose(proba.sum(), 1.0)
