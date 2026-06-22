"""Rutas centralizadas del proyecto.

Como el código está en src/ y los datos/outputs en otras carpetas, resolvemos
todo respecto de la raíz del repo (la carpeta que contiene a src/). Así los
scripts funcionan sin importar desde dónde se los corra.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "Split_clean"
OUTPUTS = ROOT / "outputs"
RUNS = ROOT / "runs"

DIRS = {
    "train": str(DATA_DIR / "train"),
    "val": str(DATA_DIR / "val"),
    "test": str(DATA_DIR / "test"),
}

OUTPUTS.mkdir(exist_ok=True)
