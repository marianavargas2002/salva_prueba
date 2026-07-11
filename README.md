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

## Pipeline completo (un solo comando)

```powershell
python scripts\pipeline.py
```

Corre en orden: descarga de datos, tests, entrenamiento base, grid search,
Optuna, y selección/promoción del modelo de producción. Se detiene en el
primer paso que falle. Es un script Python (no un Makefile) porque `make`
no viene instalado por defecto en Windows y así todo el proyecto queda en
un solo lenguaje.

### Selección del modelo de producción

```powershell
python scripts\select_best_model.py
```

Compara todas las corridas del experimento `ecg_clasificacion` (base, grid
search y Optuna) con un criterio explícito: **mayor recall de la clase
Anormal en test**, desempatando por `f1` y luego por `roc_auc` (con un test
set de 100 filas varios modelos pueden empatar exacto en recall/f1). El
ganador queda registrado en el **Model Registry de MLflow** bajo el nombre
`ecg_clasificador`, con el alias `@produccion` apuntando a esa versión — ese
alias es el mecanismo trazable para saber, en cualquier momento, cuál es
"el modelo autorizado para producción" (`mlflow.pyfunc.load_model("models:/ecg_clasificador@produccion")`).
La versión registrada queda documentada con la métrica y el run de origen
en su descripción.

## CI

`.github/workflows/ci.yml` corre en cada push y pull request: instala
dependencias, linting con **Ruff** (`ruff.toml`), los tests unitarios, y
valida que `scripts/train.py` (el pipeline de entrenamiento) se ejecuta sin
errores. Este último paso usa una muestra real de 20 pacientes commiteada en
`tests/fixtures/dataset_prueba_tecnica/` (vía la variable de entorno
`DATASET_DIR`) en vez del dataset completo de GCS — así CI no necesita
credenciales de GCP como secreto, y sigue siendo una validación real del
pipeline con datos con el mismo formato que los de producción (fechas
mixtas incluidas). Solo se valida el entrenamiento base (3 variantes); el
grid search y Optuna son extensiones más allá del mínimo de 5.4 y su
validación cruzada es más frágil con una muestra tan chica.
