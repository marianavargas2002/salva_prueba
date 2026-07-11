import mlflow
from dotenv import load_dotenv
from mlflow.tracking import MlflowClient

load_dotenv()

EXPERIMENTO = "ecg_clasificacion"
NOMBRE_MODELO_REGISTRADO = "ecg_clasificador"
ALIAS_PRODUCCION = "produccion"

# Solo runs que loguean su propio modelo entrenado (no los hijos de autolog
# de GridSearchCV, que no tienen un modelo propio comparable).
RUN_NAMES_CANDIDATOS = {
    "logistic_regression",
    "random_forest",
    "xgboost",
    "random_forest_grid_search",
    "xgboost_grid_search",
    "xgboost_optuna_recall",
}


def metrica_unificada(run, nombre: str) -> float:
    """Los scripts de grid search / optuna loguean 'test_<metrica>' para no
    chocar con las metricas de validacion cruzada; el entrenamiento base
    loguea la metrica a secas. Se unifican aqui para poder comparar todo
    en una sola tabla."""
    metrics = run.data.metrics
    return metrics.get(f"test_{nombre}", metrics.get(nombre))


def main():
    client = MlflowClient()
    experimento = mlflow.get_experiment_by_name(EXPERIMENTO)
    runs = client.search_runs([experimento.experiment_id], filter_string="status = 'FINISHED'")
    candidatos = [r for r in runs if r.info.run_name in RUN_NAMES_CANDIDATOS]

    tabla = []
    for run in candidatos:
        tabla.append({
            "run_name": run.info.run_name,
            "run_id": run.info.run_id,
            "recall": metrica_unificada(run, "recall"),
            "f1": metrica_unificada(run, "f1"),
            "roc_auc": metrica_unificada(run, "roc_auc"),
            "accuracy": metrica_unificada(run, "accuracy"),
        })

    # Desempate: recall > f1 > roc_auc. Con un test set de 100 filas, varios
    # modelos pueden empatar exacto en recall y f1 (mismos aciertos/errores
    # discretos) aunque su ranking de probabilidades (roc_auc) difiera.
    tabla.sort(key=lambda r: (r["recall"], r["f1"], r["roc_auc"]), reverse=True)

    print("Criterio de seleccion: recall (clase Anormal) en test, desempate por f1 y luego roc_auc.\n")
    print(f"{'run_name':<28} {'recall':>8} {'f1':>8} {'roc_auc':>9} {'accuracy':>10}")
    for r in tabla:
        print(f"{r['run_name']:<28} {r['recall']:>8.3f} {r['f1']:>8.3f} {r['roc_auc']:>9.3f} {r['accuracy']:>10.3f}")

    ganador = tabla[0]
    print(f"\nGanador: {ganador['run_name']} (run_id={ganador['run_id']})")

    model_uri = f"runs:/{ganador['run_id']}/model"
    version = mlflow.register_model(model_uri, NOMBRE_MODELO_REGISTRADO)

    client.set_registered_model_alias(NOMBRE_MODELO_REGISTRADO, ALIAS_PRODUCCION, version.version)
    client.update_model_version(
        NOMBRE_MODELO_REGISTRADO,
        version.version,
        description=(
            f"Seleccionado por mayor recall en test ({ganador['recall']:.3f}), "
            f"desempate por f1 ({ganador['f1']:.3f}). "
            f"Run de origen: {ganador['run_name']} ({ganador['run_id']})."
        ),
    )
    client.set_model_version_tag(NOMBRE_MODELO_REGISTRADO, version.version, "criterio_seleccion", "recall_test")
    client.set_model_version_tag(NOMBRE_MODELO_REGISTRADO, version.version, "run_id_origen", ganador["run_id"])

    print(
        f"\nRegistrado como '{NOMBRE_MODELO_REGISTRADO}' version {version.version}, "
        f"alias '@{ALIAS_PRODUCCION}'."
    )


if __name__ == "__main__":
    main()
