"""Tests de `parse_label`: nombre de archivo → etiqueta de palo normalizada.

El dataset cante100 codifica el palo en el último segmento del nombre de
archivo, e incluye varias erratas ortográficas. La normalización se hace en
`LABEL_MAP`; estos tests fijan ese comportamiento para que un cambio
accidental en el diccionario rompa el CI en vez de rompar silenciosamente
la distribución de clases.
"""

import pytest

from flamenco import LABEL_MAP, TARGET_4, parse_label


def test_parse_label_caso_estandar():
    assert parse_label("027_ManuelSotoSordero_Soleares.mp3") == "soleares"


def test_parse_label_ignora_ruta_completa():
    assert parse_label("/tmp/audio/003_Alguien_Bulerias.mp3") == "bulerias"


def test_parse_label_es_insensible_a_mayusculas():
    assert parse_label("001_X_SEGUIRIYAS.mp3") == "seguiriyas"


@pytest.mark.parametrize(
    "filename, esperado",
    [
        ("010_X_Buleria.mp3", "bulerias"),            # errata: singular
        ("011_X_Buerias.mp3", "bulerias"),            # errata: falta la 'l'
        ("012_X_Malagenasgranainas.mp3", "malaguenasgraninas"),
        ("013_X_Malaguenasgranainas.mp3", "malaguenasgraninas"),
        ("014_X_AntonioMairenaTonas.mp3", "tonas"),
    ],
)
def test_parse_label_normaliza_erratas_del_dataset(filename, esperado):
    assert parse_label(filename) == esperado


def test_parse_label_etiqueta_desconocida_se_devuelve_tal_cual():
    # No se inventa un mapeo: una etiqueta no vista pasa sin transformar,
    # lo que la hará visible en el value_counts en vez de ocultarla.
    assert parse_label("099_X_Zorongo.mp3") == "zorongo"


def test_label_map_es_idempotente():
    # Aplicar el mapeo dos veces debe dar el mismo resultado; si no, hay una
    # cadena de alias mal definida (a → b → c).
    for valor in set(LABEL_MAP.values()):
        assert LABEL_MAP.get(valor, valor) == valor


def test_las_cuatro_clases_objetivo_son_alcanzables():
    # Cada palo objetivo debe ser un valor de salida real de la normalización.
    assert TARGET_4.issubset(set(LABEL_MAP.values()))
