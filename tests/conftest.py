"""Configuración compartida de pytest.

Añade la raíz del repositorio a sys.path para que los tests puedan importar
`flamenco`, `palo_templates`, etc. sin necesidad de instalar el proyecto
como paquete.
"""

import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
