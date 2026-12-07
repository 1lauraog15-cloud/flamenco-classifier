"""Structure of PALO_TEMPLATES: required keys and positions within the 12-pulse cycle."""

import pytest

from flamenco import EXTRACTION_TEMPLATE
from palo_templates import PALO_TEMPLATES

PALOS = list(PALO_TEMPLATES)
REQUIRED_KEYS = {"cycle_length", "accents", "mode", "notes", "count_style"}


def test_the_four_target_palos():
    assert set(PALOS) == {"soleares", "seguiriyas", "bulerias", "alegrias"}


@pytest.mark.parametrize("palo", PALOS)
def test_required_keys(palo):
    missing = REQUIRED_KEYS - set(PALO_TEMPLATES[palo])
    assert not missing, f"{palo} lacks {missing}"


@pytest.mark.parametrize("palo", PALOS)
def test_twelve_pulse_cycle(palo):
    assert PALO_TEMPLATES[palo]["cycle_length"] == 12


@pytest.mark.parametrize("palo", PALOS)
def test_accents_are_distinct_positions_in_the_cycle(palo):
    accents = PALO_TEMPLATES[palo]["accents"]
    assert all(isinstance(a, int) and 1 <= a <= 12 for a in accents)
    assert len(set(accents)) == len(accents)


@pytest.mark.parametrize("palo", PALOS)
def test_perceptual_downbeat_is_an_accent(palo):
    downbeat = PALO_TEMPLATES[palo]["perceptual_downbeat"]
    assert downbeat in PALO_TEMPLATES[palo]["accents"]


@pytest.mark.parametrize("palo", [p for p in PALOS if "closing_beats" in PALO_TEMPLATES[p]])
def test_closing_beats_in_the_cycle(palo):
    assert all(1 <= b <= 12 for b in PALO_TEMPLATES[palo]["closing_beats"])


def test_seguiriya_starts_on_eight_and_the_others_on_three():
    assert PALO_TEMPLATES["seguiriyas"]["perceptual_downbeat"] == 8
    for palo in ("soleares", "bulerias", "alegrias"):
        assert PALO_TEMPLATES[palo]["perceptual_downbeat"] == 3


def test_modes():
    assert PALO_TEMPLATES["alegrias"]["mode"] == "major"
    assert PALO_TEMPLATES["soleares"]["mode"] == "phrygian"
    assert PALO_TEMPLATES["seguiriyas"]["mode"] == "phrygian"


def test_extraction_template_is_the_soleares_template():
    assert EXTRACTION_TEMPLATE is PALO_TEMPLATES["soleares"]
