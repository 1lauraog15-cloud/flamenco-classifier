"""Tests del artefacto serializado y de su consistencia con el resto del repo.

No se comprueba el rendimiento del modelo (eso está en el notebook, con CV):
se comprueba que el `.joblib` versionado sigue siendo cargable, que expone las
cuatro clases esperadas, y, lo importante para el despliegue, que las columnas
que el modelo espera coinciden exactamente con las que produce
`extract_features` y con las etiquetas que muestra `app.py`.

Ese es el fallo real que este proyecto puede tener en producción: añadir una
feature al extractor y desplegar contra un modelo entrenado sin ella.
"""

import ast
import os
import warnings

import joblib
import numpy as np
import pandas as pd
import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(REPO_ROOT, "flamenco_classifier_v3.joblib")
APP_PATH = os.path.join(REPO_ROOT, "app.py")

CLASES_ESPERADAS = {"alegrias", "bulerias", "seguiriyas", "soleares"}


@pytest.fixture(scope="module")
def modelo():
    if not os.path.exists(MODEL_PATH):
        pytest.fail(f"Falta el artefacto del modelo: {MODEL_PATH}")
    with warnings.catch_warnings():
        # sklearn avisa si la versión de deserialización no es idéntica a la de
        # entrenamiento. Se silencia aquí y se comprueba aparte (ver test de
        # requirements) para que el aviso no ensucie la salida del CI.
        warnings.simplefilter("ignore")
        return joblib.load(MODEL_PATH)


@pytest.fixture(scope="module")
def constantes_de_app():
    """Extrae constantes de `app.py` sin ejecutarlo.

    `app.py` es un script de Streamlit: importarlo dispararía la construcción de
    la interfaz. Se lee su AST y se evalúan solo las asignaciones literales.
    """
    with open(APP_PATH, encoding="utf-8") as fh:
        arbol = ast.parse(fh.read(), filename=APP_PATH)

    constantes = {}
    for nodo in arbol.body:
        if not isinstance(nodo, ast.Assign):
            continue
        for destino in nodo.targets:
            if isinstance(destino, ast.Name):
                try:
                    constantes[destino.id] = ast.literal_eval(nodo.value)
                except ValueError:
                    pass  # no es un literal (llamadas, f-strings, etc.)
    return constantes


# ── Artefacto ───────────────────────────────────────────────────────────────

def test_el_modelo_carga_y_tiene_la_estructura_esperada(modelo):
    assert isinstance(modelo, dict)
    assert set(modelo) >= {"pipeline", "feature_cols"}


def test_el_pipeline_expone_las_cuatro_clases(modelo):
    assert set(modelo["pipeline"].classes_) == CLASES_ESPERADAS


def test_el_pipeline_escala_antes_de_clasificar(modelo):
    # El escalado va dentro del pipeline a propósito: evita la fuga de datos en
    # CV y evita el doble escalado que se corrigió en la auditoría de agosto.
    pasos = [nombre for nombre, _ in modelo["pipeline"].steps]
    assert pasos[0] == "scaler"
    assert "rf" in pasos


def test_numero_de_features_documentado(modelo):
    # El README y app.py hablan de 47 features. Si cambia, deben cambiar los tres.
    assert len(modelo["feature_cols"]) == 47


def test_no_hay_columnas_duplicadas(modelo):
    cols = modelo["feature_cols"]
    assert len(set(cols)) == len(cols)


def test_predict_proba_devuelve_una_distribucion_valida(modelo):
    pipeline = modelo["pipeline"]
    cols = modelo["feature_cols"]
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(3, len(cols))), columns=cols)

    proba = pipeline.predict_proba(X)
    assert proba.shape == (3, 4)
    assert np.allclose(proba.sum(axis=1), 1.0)
    assert (proba >= 0).all() and (proba <= 1).all()


def test_predict_es_coherente_con_predict_proba(modelo):
    pipeline = modelo["pipeline"]
    cols = modelo["feature_cols"]
    rng = np.random.default_rng(1)
    X = pd.DataFrame(rng.normal(size=(5, len(cols))), columns=cols)

    esperado = pipeline.classes_[np.argmax(pipeline.predict_proba(X), axis=1)]
    assert list(pipeline.predict(X)) == list(esperado)


def test_el_orden_de_columnas_importa_y_esta_fijado(modelo):
    # Reordenar las columnas no debe pasar desapercibido: si el DataFrame de
    # entrada se construye con otro orden, las predicciones cambian.
    pipeline = modelo["pipeline"]
    cols = list(modelo["feature_cols"])
    rng = np.random.default_rng(2)
    X = pd.DataFrame(rng.normal(size=(4, len(cols))), columns=cols)
    X_desordenado = X[list(reversed(cols))]

    p_ok = pipeline.predict_proba(X)
    p_mal = pipeline.predict_proba(X_desordenado.values)  # sin nombres → posicional
    assert not np.allclose(p_ok, p_mal)


# ── Consistencia entre módulos ──────────────────────────────────────────────

def test_las_features_del_modelo_las_produce_el_extractor(modelo):
    """Cada columna esperada debe existir en la salida de `extract_features`.

    Se comprueba contra el conjunto de claves declarado por el extractor, sin
    procesar audio (eso se hace en el test de integración marcado como `slow`).
    """
    from flamenco import N_MFCC

    claves = {
        "tonica", "tonica_name", "bII_energy", "bVII_energy",
        "f0_median_hz", "f0_range_hz", "f0_std_hz", "pct_voiced",
        "spec_centroid_mean", "spec_centroid_std", "spec_rolloff_mean",
        "zcr_mean", "rms_mean", "rms_std", "tempo_bpm",
        "ratio_mayor_menor",
        "freq_tonica_pos10", "freq_bII_pos3", "harmonic_entropy_mean",
    }
    claves |= {f"chroma_rel_{i}" for i in range(12)}
    claves |= {f"mfcc_{i+1}_mean" for i in range(N_MFCC)}
    claves |= {f"mfcc_{i+1}_std" for i in range(N_MFCC)}

    faltan = set(modelo["feature_cols"]) - claves
    assert not faltan, f"El modelo espera features que el extractor no produce: {faltan}"


def test_app_declara_una_etiqueta_para_cada_clase(modelo, constantes_de_app):
    etiquetas = constantes_de_app["PALO_LABELS"]
    assert set(etiquetas) == set(modelo["pipeline"].classes_), (
        "PALO_LABELS en app.py no cubre exactamente las clases del modelo"
    )


def test_app_apunta_al_artefacto_versionado(constantes_de_app):
    # MODEL_PATH se construye con os.path.join, así que se comprueba el literal
    # del nombre de fichero que aparece en el AST del script.
    with open(APP_PATH, encoding="utf-8") as fh:
        fuente = fh.read()
    assert os.path.basename(MODEL_PATH) in fuente


def test_umbral_de_confianza_coherente_con_cuatro_clases(constantes_de_app):
    umbral = constantes_de_app["CONFIDENCE_THRESHOLD"]
    # Con 4 clases el azar da 0.25; el umbral debe estar por encima para que
    # "uncertain" signifique algo, y por debajo de 1.0 para no bloquear todo.
    assert 0.25 < umbral < 1.0
    assert umbral == pytest.approx(0.4)


def test_el_numero_de_features_del_readme_coincide_con_el_modelo(modelo):
    n = len(modelo["feature_cols"])
    with open(os.path.join(REPO_ROOT, "README.md"), encoding="utf-8") as fh:
        readme = fh.read()
    assert f"{n} " in readme or f"{n}-dimensional" in readme, (
        f"El README no menciona las {n} features del modelo actual"
    )


# ── Integración con audio sintético (lenta) ─────────────────────────────────

@pytest.mark.slow
def test_extract_features_produce_todas_las_columnas_del_modelo(modelo, tmp_path):
    """Test de integración: audio sintético → features → predicción.

    No comprueba *qué* palo predice (un tono sintético no es flamenco), sino
    que la cadena completa que corre en producción no rompe y que el DataFrame
    resultante encaja con el modelo sin columnas faltantes.
    """
    soundfile = pytest.importorskip("soundfile")
    from flamenco import extract_features
    from palo_templates import PALO_TEMPLATES

    sr, dur = 22050, 4.0
    t = np.linspace(0, dur, int(sr * dur), endpoint=False)
    # Tono con vibrato para que pyin encuentre frames voiced, más un pulso
    # periódico para que el beat-tracker devuelva beats.
    señal = 0.5 * np.sin(2 * np.pi * (220 + 4 * np.sin(2 * np.pi * 5 * t)) * t)
    señal += 0.3 * (np.sin(2 * np.pi * 2.0 * t) > 0.98) * np.sin(2 * np.pi * 1200 * t)

    ruta = tmp_path / "sintetico.wav"
    soundfile.write(ruta, señal.astype(np.float32), sr)

    feats = extract_features(str(ruta), palo_template=PALO_TEMPLATES["soleá"])

    faltan = set(modelo["feature_cols"]) - set(feats)
    assert not faltan, f"extract_features no devolvió: {sorted(faltan)}"

    X = pd.DataFrame([feats])[modelo["feature_cols"]]
    assert X.notna().all(axis=None), "Hay NaN en las features de entrada"

    proba = modelo["pipeline"].predict_proba(X)[0]
    assert proba.shape == (4,)
    assert np.isclose(proba.sum(), 1.0)
