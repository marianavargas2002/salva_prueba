import os
import sys
from pathlib import Path

import mlflow
from dotenv import load_dotenv
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from salva_ecg.data import load_pacientes  # noqa: E402
from salva_ecg.features import construir_dataset, CATEGORICAS, NUMERICAS  # noqa: E402
from salva_ecg.train import (  # noqa: E402
    RANDOM_STATE,
    construir_preprocesador,
    entrenar_y_registrar,
    obtener_variantes,
)

load_dotenv()

# DATASET_DIR permite apuntar a una muestra chica (ej. en CI); por defecto
# usa el dataset completo descargado de GCS.
RAW_DIR = Path(os.environ.get("DATASET_DIR", str(PROJECT_ROOT / "data" / "raw" / "dataset_prueba_tecnica")))

pacientes, report = load_pacientes(RAW_DIR / "pacientes.csv")
print("Reporte de limpieza:", report)

dataset = construir_dataset(pacientes, RAW_DIR / "senales")
X = dataset[NUMERICAS + CATEGORICAS]
y = (dataset["etiqueta"] == "Anormal").astype(int)  # 1 = Anormal, 0 = Normal

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
)

scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

mlflow.set_experiment("ecg_clasificacion")

resultados = []
for nombre, estimator in obtener_variantes(scale_pos_weight).items():
    preprocesador = construir_preprocesador()
    metricas = entrenar_y_registrar(nombre, estimator, preprocesador, X_train, y_train, X_test, y_test)
    resultados.append(metricas)
    print(f"{nombre}: {metricas}")

print("\nResumen:")
for r in sorted(resultados, key=lambda r: r["f1"], reverse=True):
    print(f"  {r['nombre']:<20} accuracy={r['accuracy']:.3f}  f1={r['f1']:.3f}  roc_auc={r['roc_auc']:.3f}")
