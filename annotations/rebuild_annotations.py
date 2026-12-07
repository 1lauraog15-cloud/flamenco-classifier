"""Regenerate every cleaned annotation file from the raw exports in raw/.

The raw file names are kept exactly as exported from Sonic Visualiser,
including spelling slips; MANIFEST maps each recording to its raw files and
to the options of clean_annotations.py used for it.

    python annotations/rebuild_annotations.py            # writes into annotations/
    python annotations/rebuild_annotations.py --out-dir /tmp/check
"""

import argparse
from pathlib import Path

from clean_annotations import ANN_DIR, run

RAW = ANN_DIR / "raw"

# stem (audio file name), raw files (beats first), options.
MANIFEST = [
    # Soleares: downbeat = pulse 3, 12 beats per cycle.
    ("021_JuanTalega_Soleares",
     ["021_JuanTalega_Soleares_beats.csv", "021_JuanTalega_Soleares_downbeats.csv"], {}),
    # A stray tap at 22.836 s, 0.25 s before the first regular beat, is dropped.
    ("022_TioGregorioBorrico_Soleares",
     ["022_TioGRegorioBorrico_Soleares_Beats.csv",
      "022_TioGregorioBorrico_Soleares_Downbeats.csv"], {"start": 23}),
    ("026_FernandoTerremoto_Soleares",
     ["026_FernandoTerremoto_Soleares_Beats.csv",
      "026_FernandoTerremoto_Soleares_Downbeats.csv"], {}),
    ("028_TiaAnicaLaPirinaca_Soleares",
     ["028_tiaAnicaLaPirinaca_Soleares_Beats.csv",
      "028_tiaAnicaLaPirinaca_Soleares_Downbeats.csv"], {}),
    # A test tap at 78.132 s is dropped.
    ("029_JoseMenese_Soleares",
     ["029_JoseMenese_Soleares_Beats.csv", "029_JoseMenese_Soleares_Downbeats.csv"],
     {"start": 80}),
    # Seguiriyas: cycle starts only (pulse 8 of the 12-count).
    ("031_ManuelAgujetas_Seguiriyas",
     ["031_ManuelAgujetas_Seguiriya_Downbeats.csv"], {"cycle": 5}),
    # Re-annotated; the earlier export 032_..._Downbeats.csv is superseded.
    ("032_FernandoTerremoto_Seguiriyas",
     ["032_FernandoTerremoto_Seguiriyas_DownbeatsNuevo.csv"], {"cycle": 5}),
    ("036_JuanTalega_Seguiriyas",
     ["036_JaunTalega_Seguiriyas_Downbeats.csv"], {"cycle": 5}),
    # Re-annotated; exported under a 032 prefix by mistake. The earlier export
    # 038_..._downbeats.csv is superseded.
    ("038_TiaAnicaLaPirinaca_Seguiriyas",
     ["032_TiaAnicaLaPirinaca_Seguiriyas_DownbeatsNuevo.csv"], {"cycle": 5}),
    ("039_AntonioMairena_Seguiriyas",
     ["039_AntonioMairena_Seguiriya_Downbeats.csv"], {"cycle": 5}),
    # Alegrías: downbeat = pulse 3, 12 beats per cycle.
    ("041_ElLebrijano_Alegrias",
     ["041_ElLebrijano_Alegrias_beats.csv", "041_ElLebrijano_Alegrias_Downbeats.csv"], {}),
    ("042_AntonioMairena_Alegrias",
     ["042_AntonioMairena_Alegrias_Beats.csv",
      "042_AntonioMairena_Alegrias_Downbeats.csv"], {}),
    ("046_ManuelSotoSordera_Alegrias",
     ["046_ManuelSotoSordera_Alegrias_Beats.csv",
      "046_ManuelSotoSordera_Alegrias_Downbeats.csv"], {}),
    ("048_MariaVargas_Alegrias",
     ["048_MariaVargas_Alegrias_beats.csv", "048_MariaVargas_Alegrias_downbeats.csv"], {}),
    ("049_Camaron_Alegrias",
     ["049_Camaron_Alegrias_beats.csv", "049_Camaron_Alegrias_downbeats.csv"], {}),
    # Bulerías: downbeat = pulse 6 of each group of six.
    ("051_BernardaDeUtrera_Buerias",
     ["051_BernardaDeUtrera_Buerias_Beats.csv",
      "051_BernardaDeUtrera_Buerias_downbeats.csv"], {"cycle": 6}),
    ("052_ElTurronero_Bulerias",
     ["052_ElTurronero_Bulerias_Beats.cs.csv",
      "052_ElTurronero_Bulerias_Downbeats.csv"], {"cycle": 6}),
    ("056_LaPerlaDeCadiz_Bulerias",
     ["056_LaPerlaDeCadiz_bulerias_beats.csv",
      "056_LaPerlaDeCadiz_bulerias_downbeats.cs.csv"], {"cycle": 6}),
    ("058_LaPaqueraDeJerez_Bulerias",
     ["058_LaPaqueraDeJerez_Bulerias_beats.csv",
      "058_LaPaqueraDeJerez_Bulerias_downbeats.csv"], {"cycle": 6}),
    ("059_AntonioMairena_Buleria",
     ["059_AntonioMairena_Buleria_beats.csv",
      "059_AntonioMairena_Buleria_downbeats.csv"], {"cycle": 6}),
]


def rebuild(out_dir=ANN_DIR):
    for stem, files, options in MANIFEST:
        run([RAW / f for f in files], stem=stem, out_dir=out_dir, **options)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", type=Path, default=ANN_DIR)
    rebuild(parser.parse_args().out_dir)
