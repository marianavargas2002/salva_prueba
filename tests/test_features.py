import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from salva_ecg.features import construir_dataset, extraer_features_senal


def test_extraer_features_senal_valores_esperados():
    senal = pd.DataFrame({"t_seg": [0.0, 0.004, 0.008], "ecg_mV": [-1.0, 0.0, 1.0]})

    features = extraer_features_senal(senal)

    assert features["ecg_mean"] == 0.0
    assert features["ecg_min"] == -1.0
    assert features["ecg_max"] == 1.0
    assert features["ecg_range"] == 2.0


def test_construir_dataset_junta_clinicas_y_senal(tmp_path):
    pacientes_df = pd.DataFrame(
        {
            "id_paciente": ["P0001", "P0002"],
            "edad_paciente": [40.0, 55.0],
            "sexo": ["M", "F"],
            "peso_kg": [70.0, 60.0],
            "altura_cm": [170.0, 160.0],
            "frecuencia_cardiaca_media_bpm": [70.0, 80.0],
            "etiqueta": ["Normal", "Anormal"],
        }
    )
    senales_dir = tmp_path / "senales"
    senales_dir.mkdir()
    for pid in ["P0001", "P0002"]:
        (senales_dir / f"{pid}.csv").write_text("t_seg,ecg_mV\n0.0,-0.5\n0.004,0.5\n", encoding="utf-8")

    dataset = construir_dataset(pacientes_df, senales_dir)

    assert len(dataset) == 2
    assert {"ecg_mean", "ecg_std", "ecg_min", "ecg_max", "ecg_range", "etiqueta"}.issubset(dataset.columns)
    assert list(dataset["id_paciente"]) == ["P0001", "P0002"]
