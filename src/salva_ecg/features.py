from pathlib import Path

import pandas as pd

from salva_ecg.data import load_signal

CLINICAS = ["edad_paciente", "sexo", "peso_kg", "altura_cm", "frecuencia_cardiaca_media_bpm"]
NUMERICAS = ["edad_paciente", "peso_kg", "altura_cm", "frecuencia_cardiaca_media_bpm",
             "ecg_mean", "ecg_std", "ecg_min", "ecg_max", "ecg_range"]
CATEGORICAS = ["sexo"]


def extraer_features_senal(senal_df: pd.DataFrame) -> dict:
    ecg = senal_df["ecg_mV"]
    return {
        "ecg_mean": ecg.mean(),
        "ecg_std": ecg.std(),
        "ecg_min": ecg.min(),
        "ecg_max": ecg.max(),
        "ecg_range": ecg.max() - ecg.min(),
    }


def construir_dataset(pacientes_df: pd.DataFrame, senales_dir: str | Path) -> pd.DataFrame:
    filas = []
    for _, paciente in pacientes_df.iterrows():
        senal = load_signal(paciente["id_paciente"], senales_dir)
        fila = {"id_paciente": paciente["id_paciente"]}
        fila.update({col: paciente[col] for col in CLINICAS})
        fila.update(extraer_features_senal(senal))
        fila["etiqueta"] = paciente["etiqueta"]
        filas.append(fila)
    return pd.DataFrame(filas)
