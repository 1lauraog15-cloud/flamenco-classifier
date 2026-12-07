"""Compás and harmony templates for the four target palos.

Reference data. The feature extractor reads only `cycle_length` and `accents`,
from the soleares template (EXTRACTION_TEMPLATE in flamenco.py); the other
fields document the musical description the features were designed from.
Positions are numbered in the 12-pulse count.

Sources: Asensio (class notes, ESMUC); Castro Buendía (2014); Cañizares
(Patrones estructurales de la seguiriya, soleá y alegrías).
"""

PALO_TEMPLATES = {

    "soleares": {
        "cycle_length": 12,
        "count_style": "acephalous: (12) 1 2 / 3 4 5 / 6 7 / 8 9 / 10 11",
        "accents": [3, 6, 8, 10, 12],
        # Castro Buendía: the melody starts with an intended accent on pulse 3.
        "perceptual_downbeat": 3,
        "mode": "phrygian",  # flamenco Phrygian on E
        "tension_beat": 3,
        "tension_degree": "bII",
        "resolution_beat": 10,
        "resolution_degree": "I",
        "closing_beats": [10, 11, 12],
        "closing_degree": "I",
        "closing_variant_beats": [4, 5, 6],
        "typical_degrees": ["I", "bII", "bVI"],  # most common landings: E, F, C
        "secondary_variant_degrees": ["IV", "V", "III"],
        "chords": {"I": "E", "bII": "F", "bVI": "C", "IVm_relative": "Am"},
        "secondary_dominants": ["C7", "G7", "E7"],
        "notes": "Llamada on degrees I-II; transition on pulse 3 with a dominant "
                 "seventh (FM7/F). The relative major is frequent around the "
                 "middle of the cante.",
    },

    "bulerias": {
        "cycle_length": 12,
        "count_style": "2(=12) 1 2 3 4 5 6 7 8 9 10 11; the accent on 6 is "
                       "sometimes displaced to 7",
        "accents": [12, 3, 6, 8, 10],  # listed from 12, where the count starts
        "perceptual_downbeat": 3,  # same convention as the soleá family
        # The mode varies with the style; flamenco Phrygian is the most
        # frequent in practice.
        "mode": "phrygian_or_minor_or_major",
        "mode_predominant": "phrygian",
        "tension_beat": 3,
        "tension_degree": "bII",
        "tension_degree_minor_mode": "V",
        "resolution_beat": 10,
        "resolution_degree": "I",
        "closing_beats": [10],
        "closing_variant": "before or after 10; on 4 when there is a half compás",
        "typical_degrees": ["I", "bII", "V"],
        "notes": "Richer and more variable compás than the soleá; may alternate "
                 "with a ternary compás inherited from the jaleo. Faster pulse; "
                 "librosa's default tempo estimate returns about half of it "
                 "(docs/tempo_estimation_flamenco.md).",
    },

    "alegrias": {
        "cycle_length": 12,
        "count_style": "anacrustic, numbered as the soleá",
        "accents": [3, 6, 8, 10, 12],
        "perceptual_downbeat": 3,  # same convention as the soleá family
        "mode": "major",  # tonal, not modal: the main difference from the soleá
        "tension_beat": 6,  # secondary dominant
        "tension_degree": "V/x",
        "tension_beat_2": 8,
        "resolution_beat": 10,
        "resolution_degree": "I",
        "closing_beats": [10, 11, 12],
        "closing_degree": "I",
        "closing_variant_degrees": ["IV", "V"],
        "llamada_A_degrees": ["I", "V"],
        "llamada_A_pulse_split": {"I": 5, "V": 7},  # asymmetric split of the pulses
        "llamada_cante_beats": [7, 8, 9, 10],  # leaves 11-12 to breathe
        "typical_degrees": ["I", "IV", "V"],
        "notes": "Same 12-beat compás as the soleá, but a tonal (major) system "
                 "rather than a modal one: same rhythmic positions, different "
                 "harmonic function.",
    },

    "seguiriyas": {
        "cycle_length": 12,
        "count_style": "rhythmic inversion of the soleá starting on pulse 6 "
                       "(3/4 - 6/8 instead of 6/8 - 3/4); five supports "
                       "(3 crotchets + 2 dotted crotchets)",
        # The five supports, in the order they occur from the start of the
        # cycle on 8. They fall on the positions of the soleá accents.
        "accents": [8, 10, 12, 3, 6],
        # Cante and guitar enter feeling 8 as the first strong beat of the
        # compás and of the phrase.
        "perceptual_downbeat": 8,
        "mode": "phrygian",  # the cabal is the major-mode variant
        "characteristic_bass_progression": ["D", "C", "Bb", "A"],
        "closing_start": "second half of the 6/8 bar",
        "closing_end": "first beat of the 3/4 bar",
        "closing_chord": "I (tonic arpeggio)",
        "suspensive_pattern_chord": "Gm (G-Bb-D-Bb-D)",
        "suspensive_pattern_position": "first half of the 6/8, after the falsetas",
        "family_related": ["liviana", "serrana", "cabal (major mode)"],
        "notes": "Structurally the most distinct of the four. In the 12-pulse "
                 "count its supports fall on the soleá accent positions, but the "
                 "cycle starts on 8 and the supports are uneven (2+2+3+3+2), so "
                 "the grouping differs. The position of the closing and the bass "
                 "progression D-C-Bb-A also set it apart.",
    },
}
