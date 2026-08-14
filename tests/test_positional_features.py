"""Tests de `extract_positional_features`: posicionamiento en el ciclo de 12.

Estas son las features con carga musicológica más específica del proyecto
(frecuencia de tónica en el pulso 10 = cierre; frecuencia de bII en el pulso 3
= tensión frigia), y también las más fáciles de romper con un error de índice
off-by-one. Se testean con secuencias sintéticas de grados, sin audio.

Convención de indexado bajo test:
    pos_en_ciclo = ((i - offset_beats) % cycle_length) + 1

Con el `offset_beats=-2` usado en producción, el beat 0 de librosa cae en la
posición 3 del compás. El desplazamiento real depende de la grabación —
librosa no alinea su beat 0 con el pulso 1 flamenco — pero la aritmética del
mapeo sí debe ser estable, y es lo que se fija aquí.
"""

import math

import pytest

from flamenco import extract_positional_features
from palo_templates import PALO_TEMPLATES

SOLEA = PALO_TEMPLATES["soleá"]
OFFSET = -2


def posicion_de(indice, offset=OFFSET, cycle_length=12):
    """Réplica de la aritmética de posicionado, para construir casos de prueba."""
    return ((indice - offset) % cycle_length) + 1


def test_el_beat_cero_cae_en_la_posicion_tres_con_offset_de_produccion():
    assert posicion_de(0) == 3
    assert posicion_de(7) == 10
    assert posicion_de(12) == 3  # ciclo completo


def test_secuencia_vacia_devuelve_ceros_no_nan():
    feats = extract_positional_features([], SOLEA, offset_beats=OFFSET)
    assert feats == {
        "freq_tonica_pos10": 0.0,
        "freq_bII_pos3": 0.0,
        "harmonic_entropy_mean": 0.0,
    }


def test_tonica_siempre_en_pulso_diez_da_frecuencia_uno():
    # Grado 5 (neutro) en todas partes salvo en los índices que caen en pos 10.
    degrees = [5] * 24
    for i in range(24):
        if posicion_de(i) == 10:
            degrees[i] = 0  # tónica
    feats = extract_positional_features(degrees, SOLEA, offset_beats=OFFSET)
    assert feats["freq_tonica_pos10"] == pytest.approx(1.0)


def test_tonica_nunca_en_pulso_diez_da_frecuencia_cero():
    degrees = [0] * 24
    for i in range(24):
        if posicion_de(i) == 10:
            degrees[i] = 5  # cualquier grado que no sea la tónica
    feats = extract_positional_features(degrees, SOLEA, offset_beats=OFFSET)
    assert feats["freq_tonica_pos10"] == pytest.approx(0.0)


def test_bII_en_pulso_tres_se_detecta_en_la_posicion_correcta():
    degrees = [5] * 24
    for i in range(24):
        if posicion_de(i) == 3:
            degrees[i] = 1  # bII
    feats = extract_positional_features(degrees, SOLEA, offset_beats=OFFSET)
    assert feats["freq_bII_pos3"] == pytest.approx(1.0)
    # bII en pos 3 no debe contaminar la feature de tónica en pos 10
    assert feats["freq_tonica_pos10"] == pytest.approx(0.0)


def test_frecuencia_parcial_se_calcula_como_proporcion():
    # Dos ciclos completos; tónica en pos 10 solo en el primero → 1/2.
    degrees = [5] * 24
    indices_pos10 = [i for i in range(24) if posicion_de(i) == 10]
    assert len(indices_pos10) == 2
    degrees[indices_pos10[0]] = 0
    feats = extract_positional_features(degrees, SOLEA, offset_beats=OFFSET)
    assert feats["freq_tonica_pos10"] == pytest.approx(0.5)


def test_entropia_es_casi_nula_cuando_cada_acento_repite_un_solo_grado():
    # Un mismo grado fijo en todos los beats → distribución degenerada.
    degrees = [4] * 48
    feats = extract_positional_features(degrees, SOLEA, offset_beats=OFFSET)
    assert feats["harmonic_entropy_mean"] == pytest.approx(0.0, abs=1e-3)


def test_una_secuencia_periodica_con_el_compas_tiene_entropia_nula():
    # Caso límite con sentido musical: si el grado depende solo de la posición
    # en el ciclo, cada posición de acento ve siempre el mismo grado y la
    # entropía armónica es 0. Es el comportamiento buscado — la feature mide
    # variabilidad *dentro de* una posición métrica, no variedad global.
    periodico = [i % 12 for i in range(48)]
    feats = extract_positional_features(periodico, SOLEA, offset_beats=OFFSET)
    assert feats["harmonic_entropy_mean"] == pytest.approx(0.0, abs=1e-3)


def test_entropia_crece_con_la_variedad_armonica():
    # Secuencia cuyo grado cambia de un ciclo al siguiente en la misma posición.
    fijo = [4] * 48
    variado = [(i + i // 12) % 12 for i in range(48)]
    e_fijo = extract_positional_features(fijo, SOLEA, offset_beats=OFFSET)[
        "harmonic_entropy_mean"
    ]
    e_variado = extract_positional_features(variado, SOLEA, offset_beats=OFFSET)[
        "harmonic_entropy_mean"
    ]
    assert e_variado > e_fijo


def test_el_offset_desplaza_las_posiciones_de_forma_consistente():
    # La misma secuencia leída con dos offsets distintos no puede dar la misma
    # feature posicional (si lo hiciera, el offset no estaría teniendo efecto).
    degrees = [5] * 24
    for i in range(24):
        if posicion_de(i, offset=-2) == 10:
            degrees[i] = 0
    con_offset_produccion = extract_positional_features(
        degrees, SOLEA, offset_beats=-2
    )["freq_tonica_pos10"]
    con_offset_cero = extract_positional_features(
        degrees, SOLEA, offset_beats=0
    )["freq_tonica_pos10"]
    assert con_offset_produccion == pytest.approx(1.0)
    assert con_offset_cero != pytest.approx(1.0)


@pytest.mark.parametrize("palo", ["soleá", "seguiriya", "bulería", "alegrías"])
def test_devuelve_las_tres_claves_para_todos_los_palos(palo):
    degrees = [i % 12 for i in range(36)]
    feats = extract_positional_features(
        degrees, PALO_TEMPLATES[palo], offset_beats=OFFSET
    )
    assert set(feats) == {
        "freq_tonica_pos10",
        "freq_bII_pos3",
        "harmonic_entropy_mean",
    }
    assert all(isinstance(v, float) and not math.isnan(v) for v in feats.values())
