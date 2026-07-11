import sys
from pathlib import Path

import mlflow
from dotenv import load_dotenv
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from salva_ecg.data import load_pacientes  # noqa: E402
from salva_ecg.features import construir_dataset, CATEGORICAS, NUMERICAS  # noqa: E402
from salva_ecg.train import RANDOM_STATE, construir_preprocesador, entrenar_con_optuna  # noqa: E402

load_dotenv()

RAW_DIR = PROJECT_ROOT / "data" / "raw" / "dataset_prueba_tecnica"
N_TRIALS = 30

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

resultado = entrenar_con_optuna(
    "xgboost_optuna_recall",
    construir_preprocesador(),
    X_train,
    y_train,
    X_test,
    y_test,
    scale_pos_weight=scale_pos_weight,
    n_trials=N_TRIALS,
)

print(f"\nMejores hiperparámetros: {resultado['best_params']}")
print(f"Recall promedio en CV (objetivo optimizado): {resultado['best_cv_recall']:.3f}")
print(
    "Métricas en test -> "
    f"recall={resultado['recall']:.3f}  precision={resultado['precision']:.3f}  "
    f"f1={resultado['f1']:.3f}  accuracy={resultado['accuracy']:.3f}  roc_auc={resultado['roc_auc']:.3f}"
)
