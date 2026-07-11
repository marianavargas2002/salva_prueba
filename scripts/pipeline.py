import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

PASOS = [
    ("Descarga de datos desde GCS", ["scripts/download_from_gcs.py"]),
    ("Tests unitarios", ["-m", "pytest", "tests/", "-q"]),
    ("Entrenamiento base (3 variantes)", ["scripts/train.py"]),
    ("Grid search (Random Forest + XGBoost)", ["scripts/train_grid_search.py"]),
    ("Optimizacion bayesiana con Optuna (XGBoost, recall)", ["scripts/train_optuna.py"]),
    ("Seleccion y promocion del modelo de produccion", ["scripts/select_best_model.py"]),
]


def main():
    for titulo, args in PASOS:
        print(f"\n{'=' * 70}\n{titulo}\n{'=' * 70}", flush=True)
        resultado = subprocess.run([sys.executable, *args], cwd=PROJECT_ROOT)
        if resultado.returncode != 0:
            print(f"\nEl paso '{titulo}' fallo (codigo {resultado.returncode}). Pipeline detenido.", flush=True)
            sys.exit(resultado.returncode)

    print(f"\n{'=' * 70}\nPipeline completo, sin errores.\n{'=' * 70}", flush=True)


if __name__ == "__main__":
    main()
