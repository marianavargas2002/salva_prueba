import json
import sys
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import salva_ecg.api as api_module
from salva_ecg.api import app, get_model, get_model_version, registrar_prediccion


class ModeloFalso:
    def predict_proba(self, X):
        return np.array([[0.2, 0.8]] * len(X))


app.dependency_overrides[get_model] = lambda: ModeloFalso()
app.dependency_overrides[get_model_version] = lambda: "1"

client = TestClient(app)


@pytest.fixture(autouse=True)
def log_path_temporal(tmp_path, monkeypatch):
    monkeypatch.setattr(api_module, "LOG_PATH", tmp_path / "predicciones.jsonl")
    return tmp_path / "predicciones.jsonl"


PACIENTE_VALIDO = {
    "id_paciente": "P9999",
    "edad_paciente": 55,
    "sexo": "M",
    "peso_kg": 80.0,
    "altura_cm": 175.0,
    "frecuencia_cardiaca_media_bpm": 90.0,
    "senal_ecg_mv": [0.01, -0.02, 0.03, -0.01, 0.02],
}


def test_predecir_devuelve_prediccion_valida():
    respuesta = client.post("/predecir", json=PACIENTE_VALIDO)

    assert respuesta.status_code == 200
    cuerpo = respuesta.json()
    assert cuerpo["id_paciente"] == "P9999"
    assert cuerpo["etiqueta_predicha"] == "Anormal"
    assert cuerpo["probabilidad_anormal"] == 0.8
    assert cuerpo["version_modelo"] == "1"


def test_predecir_campo_faltante_devuelve_422():
    paciente_incompleto = {k: v for k, v in PACIENTE_VALIDO.items() if k != "peso_kg"}

    respuesta = client.post("/predecir", json=paciente_incompleto)

    assert respuesta.status_code == 422


def test_predecir_senal_vacia_devuelve_422():
    paciente_senal_vacia = {**PACIENTE_VALIDO, "senal_ecg_mv": []}

    respuesta = client.post("/predecir", json=paciente_senal_vacia)

    assert respuesta.status_code == 422


def test_salud_responde_ok():
    respuesta = client.get("/salud")

    assert respuesta.status_code == 200
    assert respuesta.json() == {"status": "ok", "version_modelo": "1"}


def test_predecir_registra_prediccion_en_el_log(log_path_temporal):
    client.post("/predecir", json=PACIENTE_VALIDO)

    lineas = log_path_temporal.read_text(encoding="utf-8").splitlines()
    assert len(lineas) == 1
    registro = json.loads(lineas[0])
    assert registro["etiqueta_predicha"] == "Anormal"
    assert registro["probabilidad_anormal"] == 0.8
    assert registro["version_modelo"] == "1"
    assert "id_paciente" not in registro
    assert "id_paciente_hash" in registro


def test_registrar_prediccion_no_falla_si_no_puede_escribir(monkeypatch):
    monkeypatch.setattr(api_module, "LOG_PATH", Path("Z:/ruta/que/no/existe/predicciones.jsonl"))

    registrar_prediccion("P0001", {"edad_paciente": 40}, 0.5, "Normal", "1")
