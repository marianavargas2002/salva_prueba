# Salva Health — Clasificación de ECG (prueba técnica MLOps)

Proyecto de prueba técnica para el cargo de Ingeniero/a de IA (MLOps/AI Ops).
Objetivo: construir la infraestructura reproducible, trazable y automatizada
alrededor de un modelo simple de clasificación de ECG (Normal / Anormal).

> En construcción: entrenamiento, pipeline, CI y reporte técnico se agregan
> en pasos posteriores de este mismo repositorio.

## Estructura

```
.
├── credentials/        # clave de servicio de GCP (gitignored, no versionada)
├── data/raw/            # dataset local (gitignored, se descarga desde GCS)
├── src/salva_ecg/       # paquete Python del proyecto
├── scripts/             # scripts de soporte (ej. subida/descarga de datos)
├── notebooks/           # exploración (si aplica)
├── tests/                # pruebas unitarias
├── reports/              # reporte técnico entregable
├── requirements.txt
└── .env.example
```

## Datos

El dataset (`pacientes.csv` + señales ECG en `senales/`) no se versiona en
Git: vive en un bucket de Google Cloud Storage (`prueba-salva-2026`) y se
sube/descarga con `scripts/upload_to_gcs.py`.

## Setup

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env   # completar con tus credenciales locales
```
