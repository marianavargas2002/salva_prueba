# Salva Health — Clasificación de ECG (prueba técnica MLOps)

Proyecto de prueba técnica para el cargo de Ingeniero/a de IA (MLOps/AI Ops).
Objetivo: construir la infraestructura reproducible, trazable y automatizada
alrededor de un modelo simple de clasificación de ECG (Normal / Anormal).



## Estructura

```
.
├── credentials/        # clave de servicio de GCP (gitignored, no versionada)
├── data/raw/            # dataset local (gitignored, se descarga desde GCS)
├── src/salva_ecg/       # paquete Python del proyecto
├── scripts/             # scripts de soporte 
├── notebooks/           # exploración (si aplica)
├── tests/                # pruebas unitarias
├── reports/              
├── requirements.txt
└── .env.example
```

## Datos

El dataset (`pacientes.csv` + señales ECG en `senales/`) no se versiona en
Git: vive en un bucket de Google Cloud Storage (`prueba-salva-2026`).

- `scripts/upload_to_gcs.py` — sube `data/raw/dataset_prueba_tecnica/` al bucket.
- `scripts/download_from_gcs.py` — descarga el dataset del bucket a
  `data/raw/dataset_prueba_tecnica/` (idempotente: omite archivos ya
  descargados). 

La limpieza reutilizable (parseo de fechas, deduplicación de pacientes) vive
en `src/salva_ecg/data.py` y la usan tanto el notebook de EDA como el futuro
pipeline de entrenamiento.

## Setup

```powershell
python -m venv salva
salva\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env   
python scripts\download_from_gcs.py
```

## Notebooks

- `notebooks/01_eda.ipynb` — exploración de variables clínicas, balance de
  clases y señales ECG, y documentación de los problemas de calidad del
  dataset.

## Entrenamiento

```powershell
python scripts\train.py
```

Entrena 3 variantes (`logistic_regression`, `random_forest`, `xgboost`) sobre
features clínicas (`edad_paciente`, `sexo`, `peso_kg`, `altura_cm`,
`frecuencia_cardiaca_media_bpm`) + estadísticas simples de la señal ECG
(`ecg_mean`, `ecg_std`, `ecg_min`, `ecg_max`, `ecg_range`), con imputación de
nulos dentro de un `sklearn.Pipeline` (sin fuga de datos entre train/test).
Cada variante queda registrada en MLflow (parámetros, métricas y el modelo)
bajo el experimento `ecg_clasificacion`, en modo local (`mlruns/`, no
versionado). Para inspeccionar los resultados:

```powershell
python -m mlflow ui
```


### Optimización de hiperparámetros

```powershell
python scripts\train_grid_search.py
python scripts\train_optuna.py
```

- `train_grid_search.py` — `GridSearchCV` (cv=5) sobre `random_forest` y
  `xgboost`, optimizando `f1`.
- `train_optuna.py` — búsqueda bayesiana con **Optuna** (30 trials, cv=5)
  sobre `xgboost`, optimizando **recall** de la clase `Anormal` en vez de
  f1/accuracy. Justificación clínica: en un tamizaje de ECG, no detectar un
  caso Anormal (falso negativo) es más costoso que una falsa alarma, así que
  el criterio de búsqueda prioriza no dejar pasar casos anormales por
  encima de la precisión general. Los hiperparámetros probados y su valor
  objetivo (`recall` en CV) quedan como tabla adjunta al run en MLflow
  (`optuna_trials.json`), y el run final se etiqueta `tipo=optuna_recall`
  para distinguirlo de las corridas base y del grid search (`tipo=grid_search`).
