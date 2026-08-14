"""Tests estructurales de `PALO_TEMPLATES`.

Las plantillas son datos musicológicos escritos a mano (Asensio, Castro Buendía
2014, Cañizares) y se editan a mano. Estos tests no validan la musicología —
eso es juicio de dominio — sino el contrato estructural del que depende el
código de extracción: claves presentes, tipos correctos, posiciones dentro del
rango 1–12.
"""

import pytest

from flamenco import LABEL_TO_TEMPLATE, FALLBACK_TEMPLATE, TARGET_4
from palo_templates import PALO_TEMPLATES, to_dataframe

PALOS = list(PALO_TEMPLATES)
CLAVES_OBLIGATORIAS = {"cycle_length", "accents", "mode", "notes", "count_style"}


def test_estan_los_cuatro_palos_objetivo():
    assert set(PALOS) == {"soleá", "seguiriya", "bulería", "alegrías"}


@pytest.mark.parametrize("palo", PALOS)
def test_claves_obligatorias_presentes(palo):
    faltan = CLAVES_OBLIGATORIAS - set(PALO_TEMPLATES[palo])
    assert not faltan, f"{palo} no define: {sorted(faltan)}"


@pytest.mark.parametrize("palo", PALOS)
def test_ciclo_de_doce_pulsos(palo):
    # Los cuatro palos se eligieron precisamente por compartir compás de 12;
    # si alguno deja de tenerlo, la comparación posicional pierde sentido.
    assert PALO_TEMPLATES[palo]["cycle_length"] == 12


@pytest.mark.parametrize("palo", PALOS)
def test_acentos_son_posiciones_validas_y_sin_repetir(palo):
    accents = PALO_TEMPLATES[palo]["accents"]
    assert isinstance(accents, list) and accents
    assert all(isinstance(a, int) for a in accents)
    assert all(1 <= a <= 12 for a in accents), f"{palo}: acento fuera de 1–12"
    assert len(set(accents)) == len(accents), f"{palo}: acentos duplicados"


@pytest.mark.parametrize("palo", PALOS)
def test_downbeat_perceptual_dentro_del_ciclo_y_es_un_acento(palo):
    downbeat = PALO_TEMPLATES[palo]["perceptual_downbeat"]
    assert 1 <= downbeat <= 12
    assert downbeat in PALO_TEMPLATES[palo]["accents"]


@pytest.mark.parametrize("palo", PALOS)
def test_los_beats_de_cierre_estan_dentro_del_ciclo(palo):
    cierre = PALO_TEMPLATES[palo].get("cierre_beats")
    if cierre is None:
        pytest.skip(f"{palo} describe el cierre en prosa, no como lista de pulsos")
    assert all(1 <= b <= 12 for b in cierre)


def test_la_seguiriya_entra_por_el_ocho_no_por_el_tres():
    # Rasgo estructural que justifica incluirla: es la única de las cuatro que
    # no percibe el pulso 3 como primer tiempo fuerte de la frase.
    assert PALO_TEMPLATES["seguiriya"]["perceptual_downbeat"] == 8
    for palo in ("soleá", "bulería", "alegrías"):
        assert PALO_TEMPLATES[palo]["perceptual_downbeat"] == 3


def test_las_alegrias_son_el_unico_palo_en_modo_mayor():
    # La diferencia clave frente a la soleá no es rítmica sino de sistema:
    # mismo compás de 12, armonía tonal en vez de modal.
    assert PALO_TEMPLATES["alegrías"]["mode"] == "major"
    assert PALO_TEMPLATES["soleá"]["mode"] == "phrygian"
    assert PALO_TEMPLATES["seguiriya"]["mode"] == "phrygian"


def test_todas_las_etiquetas_objetivo_mapean_a_una_plantilla_existente():
    for etiqueta in TARGET_4:
        clave = LABEL_TO_TEMPLATE[etiqueta]
        assert clave in PALO_TEMPLATES, f"{etiqueta} → {clave} no existe"


def test_la_plantilla_de_respaldo_existe():
    assert FALLBACK_TEMPLATE in PALO_TEMPLATES


def test_to_dataframe_aplana_sin_perder_atributos():
    df = to_dataframe(PALO_TEMPLATES)
    assert set(df.columns) == {"palo", "atributo", "valor"}
    esperado = sum(len(attrs) for attrs in PALO_TEMPLATES.values())
    assert len(df) == esperado
    assert set(df["palo"]) == set(PALOS)
