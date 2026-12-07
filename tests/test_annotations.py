"""Cleaning of the manual annotations and the tempo comparison built on them."""

import filecmp

import numpy as np
import pytest

import clean_annotations as ca
from rebuild_annotations import MANIFEST, rebuild
from tempo_metrical_level import correction
from tempo_vs_annotations import exact_mannwhitney, nearest_factor


def test_double_tap_is_dropped():
    t = np.r_[np.arange(0, 5, 0.5), 2.05]
    assert len(ca.clean_beats(np.sort(t), 12)) == 10


def test_missed_tap_is_interpolated_at_the_midpoint():
    t = np.delete(np.arange(0, 10, 0.5), 7)  # 3.5 s missing
    out = ca.clean_beats(t, 12)
    assert len(out) == 20
    assert 3.5 in np.round(out, 6)


def test_seguiriya_supports_are_not_interpolated():
    t = np.array([0, 0.5, 1.0, 1.75, 2.5, 3.0, 3.5, 4.0, 5.0])
    assert len(ca.clean_beats(t, ca.SEGUIRIYA_SUPPORTS)) == len(t)


def test_downbeats_snap_and_off_phase_or_duplicate_ones_are_dropped():
    beats = np.arange(0, 12, 0.5)  # 24 beats
    d = np.array([1.04, 7.02, 7.1, 9.0])  # beats 2 and 14; a duplicate; off phase
    assert ca.snap_downbeats(d, beats, 12) == [2, 14]


def test_no_downbeat_near_a_beat_is_an_error():
    with pytest.raises(ca.AnnotationError):
        ca.snap_downbeats(np.array([100.0]), np.arange(0, 10, 0.5), 12)


def test_beats_exported_twice_is_an_error():
    beats = np.arange(0, 10, 0.5)
    with pytest.raises(ca.AnnotationError):
        ca.clean_pair(beats, beats)


def test_nothing_after_start_is_an_error():
    with pytest.raises(ca.AnnotationError):
        ca.trim(np.array([1.0, 2.0]), 5.0, 60.0, "beats")


def test_excerpt_is_cut_at_max_len():
    assert ca.trim(np.arange(0, 100.0), 0.0, 60.0, "beats")[-1] == 60.0


def test_seguiriya_downbeats_span_twelve_pulses():
    assert ca.pulses_between_downbeats(ca.SEGUIRIYA_SUPPORTS) == 12
    assert ca.pulses_between_downbeats(6) == 6


@pytest.mark.parametrize("name, stem", [
    ("021_JuanTalega_Soleares_beats.csv", "021_JuanTalega_Soleares"),
    ("022_X_Soleares_Beats.csv", "022_X_Soleares"),
    ("052_X_Bulerias_Beats.cs.csv", "052_X_Bulerias"),
    ("032_X_Seguiriyas_DownbeatsNuevo.csv", "032_X_Seguiriyas"),
])
def test_default_stem(name, stem):
    assert ca.default_stem(name) == stem


def test_rebuild_reproduces_the_committed_files(tmp_path):
    rebuild(tmp_path)
    for stem, files, _ in MANIFEST:
        layers = ["downbeats"] if len(files) == 1 else ["beats", "downbeats"]
        for layer in layers:
            name = f"{stem}_{layer}.csv"
            assert filecmp.cmp(tmp_path / name, ca.ANN_DIR / name, shallow=False), name


def test_nearest_factor():
    assert nearest_factor(0.5)[0] == "x1/2"
    assert nearest_factor(2.1)[0] == "x2"
    assert nearest_factor(0.6)[0] == "x2/3"
    assert nearest_factor(0.55)[1] == pytest.approx(0.1)


def test_range_correction():
    assert correction(125.0, "bulerias")[0] == "x3/2"  # 250 at x2 is above 240
    assert correction(117.0, "bulerias")[0] == "x2"
    assert correction(172.3, "alegrias")[0] == "none"


def test_exact_mannwhitney_complete_separation():
    u, p = exact_mannwhitney(np.arange(5, 10.0), np.arange(5.0))
    assert u == 25 and p == pytest.approx(2 / 252)
