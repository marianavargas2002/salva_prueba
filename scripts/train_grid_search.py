import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import mlflow
import mlflow.sklearn
from dotenv import load_dotenv
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from salva_ecg.data import load_pacientes  # noqa: E402
from salva_ecg.features import construir_dataset, CATEGORICAS, NUMERICAS  # noqa: E402
from salva_ecg.train import (  # noqa: E402
    RANDOM_STATE,
    construir_preprocesador,
    entrenar_con_grid_search,
    obtener_grids,
)

load_dotenv()

RAW_DIR = PROJECT_ROOT / "data" / "raw" / "dataset_prueba_tecnica"

pacientes, report = load_pacientes(RAW_DIR / "pacientes.csv")
print("Reporte de limpieza:", report)

dataset = construir_dataset(pacientes, RAW_DIR / "senales")
X = dataset[NUMERICAS + CATEGORICAS]
y = (dataset["etiqueta"] == "Anormal").astype(int)  # 1 = Anormal, 0 = Normal

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
)

mlflow.set_experiment("ecg_clasificacion")
mlflow.sklearn.autolog(max_tuning_runs=5, log_models=True, silent=True)

resultados = []
for nombre, (estimator, param_grid) in obtener_grids().items():
    preprocesador = construir_preprocesador()
    resultado = entrenar_con_grid_search(
        nombre, estimator, param_grid, preprocesador, X_train, y_train, X_test, y_test
    )
    resultados.append(resultado)
    print(f"{nombre}: mejores params={resultado['best_params']}  cv_f1={resultado['best_cv_score']:.3f}")
    print(f"  test -> accuracy={resultado['accuracy']:.3f}  f1={resultado['f1']:.3f}  roc_auc={resultado['roc_auc']:.3f}")

print("\nResumen (ordenado por f1 en test):")
for r in sorted(resultados, key=lambda r: r["f1"], reverse=True):
    print(f"  {r['nombre']:<25} f1={r['f1']:.3f}  roc_auc={r['roc_auc']:.3f}  best_params={r['best_params']}")
