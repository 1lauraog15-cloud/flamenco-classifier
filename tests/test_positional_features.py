"""extract_positional_features: placing beats in the 12-pulse cycle.

Beat i goes to position ((i - offset_beats) mod 12) + 1. With the production
offset of -2, librosa's beat 0 lands on position 3. The tests use synthetic
sequences of chroma degrees, without audio.
"""

import math

import pytest

from flamenco import extract_positional_features
from palo_templates import PALO_TEMPLATES

SOLEARES = PALO_TEMPLATES["soleares"]
OFFSET = -2


def indices_at(position, n, offset=OFFSET):
    return [i for i in range(n) if ((i - offset) % 12) + 1 == position]


def test_beat_zero_lands_on_position_three():
    degrees = [5] * 12
    degrees[0] = 1  # bII on beat 0 only
    feats = extract_positional_features(degrees, SOLEARES, offset_beats=OFFSET)
    assert feats["freq_bII_pos3"] == 1.0


def test_empty_sequence_gives_zeros():
    feats = extract_positional_features([], SOLEARES, offset_beats=OFFSET)
    assert feats == {"freq_tonica_pos10": 0.0, "freq_bII_pos3": 0.0,
                     "harmonic_entropy_mean": 0.0}


def test_tonic_always_on_position_ten():
    degrees = [5] * 24
    for i in indices_at(10, 24):
        degrees[i] = 0
    feats = extract_positional_features(degrees, SOLEARES, offset_beats=OFFSET)
    assert feats["freq_tonica_pos10"] == pytest.approx(1.0)


def test_tonic_never_on_position_ten():
    degrees = [0] * 24
    for i in indices_at(10, 24):
        degrees[i] = 5
    feats = extract_positional_features(degrees, SOLEARES, offset_beats=OFFSET)
    assert feats["freq_tonica_pos10"] == pytest.approx(0.0)


def test_bII_on_position_three_does_not_affect_position_ten():
    degrees = [5] * 24
    for i in indices_at(3, 24):
        degrees[i] = 1
    feats = extract_positional_features(degrees, SOLEARES, offset_beats=OFFSET)
    assert feats["freq_bII_pos3"] == pytest.approx(1.0)
    assert feats["freq_tonica_pos10"] == pytest.approx(0.0)


def test_partial_frequency_is_a_proportion():
    degrees = [5] * 24
    first, second = indices_at(10, 24)
    degrees[first] = 0
    feats = extract_positional_features(degrees, SOLEARES, offset_beats=OFFSET)
    assert feats["freq_tonica_pos10"] == pytest.approx(0.5)


def test_entropy_is_zero_for_a_constant_degree():
    feats = extract_positional_features([4] * 48, SOLEARES, offset_beats=OFFSET)
    assert feats["harmonic_entropy_mean"] == pytest.approx(0.0, abs=1e-3)


def test_entropy_is_zero_when_the_degree_depends_only_on_the_position():
    # The feature measures variability within a metrical position.
    periodic = [i % 12 for i in range(48)]
    feats = extract_positional_features(periodic, SOLEARES, offset_beats=OFFSET)
    assert feats["harmonic_entropy_mean"] == pytest.approx(0.0, abs=1e-3)


def test_entropy_grows_with_harmonic_variety():
    fixed = extract_positional_features([4] * 48, SOLEARES, offset_beats=OFFSET)
    varied = extract_positional_features([(i + i // 12) % 12 for i in range(48)],
                                         SOLEARES, offset_beats=OFFSET)
    assert varied["harmonic_entropy_mean"] > fixed["harmonic_entropy_mean"]


def test_offset_shifts_the_positions():
    degrees = [5] * 24
    for i in indices_at(10, 24, offset=-2):
        degrees[i] = 0
    assert extract_positional_features(degrees, SOLEARES, offset_beats=-2)[
        "freq_tonica_pos10"] == pytest.approx(1.0)
    assert extract_positional_features(degrees, SOLEARES, offset_beats=0)[
        "freq_tonica_pos10"] != pytest.approx(1.0)


@pytest.mark.parametrize("palo", list(PALO_TEMPLATES))
def test_three_finite_values_for_every_template(palo):
    feats = extract_positional_features([i % 12 for i in range(36)],
                                        PALO_TEMPLATES[palo], offset_beats=OFFSET)
    assert set(feats) == {"freq_tonica_pos10", "freq_bII_pos3", "harmonic_entropy_mean"}
    assert all(isinstance(v, float) and not math.isnan(v) for v in feats.values())
