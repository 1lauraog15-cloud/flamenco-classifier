"""parse_label: file name -> palo label, including the spelling slips in cante100."""

import pytest

from flamenco import LABEL_MAP, TARGET_4, parse_label


def test_standard_name():
    assert parse_label("046_ManuelSotoSordera_Alegrias.mp3") == "alegrias"


def test_full_path_is_ignored():
    assert parse_label("/tmp/audio/003_Someone_Bulerias.mp3") == "bulerias"


def test_case_insensitive():
    assert parse_label("001_X_SEGUIRIYAS.mp3") == "seguiriyas"


@pytest.mark.parametrize(
    "filename, expected",
    [
        ("010_X_Buleria.mp3", "bulerias"),
        ("011_X_Buerias.mp3", "bulerias"),
        ("012_X_Malagenasgranainas.mp3", "malaguenasgraninas"),
        ("013_X_Malaguenasgranainas.mp3", "malaguenasgraninas"),
        ("014_X_AntonioMairenaTonas.mp3", "tonas"),
    ],
)
def test_dataset_spelling_slips(filename, expected):
    assert parse_label(filename) == expected


def test_unknown_label_is_returned_unchanged():
    assert parse_label("099_X_Zorongo.mp3") == "zorongo"


def test_label_map_has_no_alias_chains():
    for value in set(LABEL_MAP.values()):
        assert LABEL_MAP.get(value, value) == value


def test_the_four_target_palos_are_reachable():
    assert TARGET_4.issubset(set(LABEL_MAP.values()))
