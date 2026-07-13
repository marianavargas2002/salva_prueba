import hashlib
import json
import logging
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Literal

import mlflow.sklearn
import pandas as pd
from fastapi import Depends, FastAPI, HTTPException
from mlflow.tracking import MlflowClient
from pydantic import BaseModel, Field

from salva_ecg.features import CATEGORICAS, NUMERICAS, extraer_features_senal

logger = logging.getLogger("salva_ecg.api")

MODEL_NAME = "ecg_clasificador"
MODEL_ALIAS = "produccion"

LOG_PATH = Path(__file__).resolve().parent.parent.parent / "logs" / "predicciones.jsonl"

app = FastAPI(title="Salva Health - Clasificador de ECG")


class PacienteRequest(BaseModel):
    id_paciente: str
    edad_paciente: float
    sexo: Literal["M", "F"]
    peso_kg: float
    altura_cm: float
    frecuencia_cardiaca_media_bpm: float
    senal_ecg_mv: list[float] = Field(min_length=1)


class PrediccionResponse(BaseModel):
    id_paciente: str
    etiqueta_predicha: Literal["Normal", "Anormal"]
    probabilidad_anormal: float
    version_modelo: str


@lru_cache
def get_model():
    # mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@{MODEL_ALIAS}") falla
    # con "No such artifact: ''" en esta version de MLflow (bug al resolver
    # un alias de modelo registrado contra el nuevo esquema de "logged
    # models"). Resolver primero la version via MlflowClient y cargar por
    # su `source` (la referencia interna al logged model) si evita el bug.
    mv = MlflowClient().get_model_version_by_alias(MODEL_NAME, MODEL_ALIAS)
    return mlflow.sklearn.load_model(mv.source)


@lru_cache
def get_model_version() -> str:
    mv = MlflowClient().get_model_version_by_alias(MODEL_NAME, MODEL_ALIAS)
    return str(mv.version)


def registrar_prediccion(id_paciente: str, fila_features: dict, probabilidad_anormal: float, etiqueta: str, version: str) -> None:
    id_paciente_hash = hashlib.sha256(id_paciente.encode()).hexdigest()[:12]
    registro = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "id_paciente_hash": id_paciente_hash,
        **fila_features,
        "probabilidad_anormal": probabilidad_anormal,
        "etiqueta_predicha": etiqueta,
        "version_modelo": version,
    }
    try:
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(LOG_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(registro) + "\n")
    except OSError:
        logger.warning("No se pudo escribir el log de prediccion para %s", id_paciente_hash)


@app.get("/salud")
def salud(modelo=Depends(get_model), version=Depends(get_model_version)):
    return {"status": "ok", "version_modelo": version}


@app.post("/predecir", response_model=PrediccionResponse)
def predecir(paciente: PacienteRequest, modelo=Depends(get_model), version=Depends(get_model_version)):
    try:
        senal_df = pd.DataFrame({"ecg_mV": paciente.senal_ecg_mv})
        fila = {
            "edad_paciente": paciente.edad_paciente,
            "sexo": paciente.sexo,
            "peso_kg": paciente.peso_kg,
            "altura_cm": paciente.altura_cm,
            "frecuencia_cardiaca_media_bpm": paciente.frecuencia_cardiaca_media_bpm,
        }
        fila.update(extraer_features_senal(senal_df))

        X = pd.DataFrame([fila])[NUMERICAS + CATEGORICAS]
        probabilidad_anormal = float(modelo.predict_proba(X)[0, 1])
        etiqueta = "Anormal" if probabilidad_anormal >= 0.5 else "Normal"

        registrar_prediccion(paciente.id_paciente, fila, probabilidad_anormal, etiqueta, version)

        return PrediccionResponse(
            id_paciente=paciente.id_paciente,
            etiqueta_predicha=etiqueta,
            probabilidad_anormal=probabilidad_anormal,
            version_modelo=version,
        )
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Error al generar prediccion para paciente %s", paciente.id_paciente)
        raise HTTPException(status_code=500, detail="Error interno al generar la prediccion") from exc
