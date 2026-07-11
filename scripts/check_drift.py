import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from salva_ecg.data import load_pacientes  # noqa: E402
from salva_ecg.features import CATEGORICAS, NUMERICAS, construir_dataset  # noqa: E402

RAW_DIR = PROJECT_ROOT / "data" / "raw" / "dataset_prueba_tecnica"
LOG_PATH = PROJECT_ROOT / "logs" / "predicciones.jsonl"
REPORTS_DIR = PROJECT_ROOT / "reports" / "drift"
COLUMNAS = NUMERICAS + CATEGORICAS
UMBRAL_SHARE_DRIFT = 0.3
MINIMO_FILAS_ACTUAL = 10


def cargar_referencia() -> pd.DataFrame:
    pacientes, _ = load_pacientes(RAW_DIR / "pacientes.csv")
    dataset = construir_dataset(pacientes, RAW_DIR / "senales")
    return dataset[COLUMNAS]


def cargar_actual() -> pd.DataFrame | None:
    if not LOG_PATH.exists():
        return None
    filas = [json.loads(linea) for linea in LOG_PATH.read_text(encoding="utf-8").splitlines() if linea.strip()]
    if len(filas) < MINIMO_FILAS_ACTUAL:
        return None
    return pd.DataFrame(filas)[COLUMNAS]


def main() -> int:
    actual = cargar_actual()
    if actual is None:
        print(
            f"No hay suficientes datos de produccion todavia en {LOG_PATH} "
            f"(minimo {MINIMO_FILAS_ACTUAL} predicciones). Nada que comparar."
        )
        return 0

    referencia = cargar_referencia()

    report = Report(metrics=[DataDriftPreset()])
    resultado = report.run(reference_data=referencia, current_data=actual)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    salida_html = REPORTS_DIR / f"reporte_drift_{timestamp}.html"
    resultado.save_html(str(salida_html))

    metricas = resultado.dict()["metrics"]
    resumen = next(m for m in metricas if m["metric_name"].startswith("DriftedColumnsCount"))
    share_drift = resumen["value"]["share"]

    print(f"Referencia: {len(referencia)} filas  |  Actual: {len(actual)} filas")
    print(f"Columnas con drift: {resumen['value']['count']:.0f} de {len(COLUMNAS)} ({share_drift:.0%})")
    for m in metricas:
        if m["metric_name"].startswith("ValueDrift"):
            print(f"  {m['metric_name']}: {m['value']:.4f}")
    print(f"Reporte HTML: {salida_html}")

    if share_drift > UMBRAL_SHARE_DRIFT:
        print(f"\nALERTA: {share_drift:.0%} de las columnas muestran drift (umbral: {UMBRAL_SHARE_DRIFT:.0%}).")
        return 1

    print("\nSin drift significativo.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
