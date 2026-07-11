import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from salva_ecg.data import load_pacientes, load_signal, parse_fecha_registro


def test_parse_fecha_registro_soporta_los_3_formatos():
    serie = pd.Series(["2023-10-04", "27/01/2023", "August 19, 2023", None])
    parsed = parse_fecha_registro(serie)

    assert parsed.tolist()[:3] == [
        pd.Timestamp("2023-10-04"),
        pd.Timestamp("2023-01-27"),
        pd.Timestamp("2023-08-19"),
    ]
    assert pd.isna(parsed.iloc[3])


def test_load_pacientes_deduplica_y_reporta(tmp_path):
    csv_path = tmp_path / "pacientes.csv"
    csv_path.write_text(
        "id_paciente,edad_paciente,sexo,peso_kg,altura_cm,fecha_registro,"
        "frecuencia_cardiaca_media_bpm,derivacion_ecg,frecuencia_muestreo_hz,etiqueta\n"
        "P0001,50.0,M,70.0,170.0,2023-01-15,70.0,II,250,Normal\n"
        "P0001,50.0,M,70.5,170.0,2023-01-15,70.0,II,250,Normal\n"
        "P0002,,F,60.0,160.0,15/01/2023,80.0,II,250,Anormal\n",
        encoding="utf-8",
    )

    df, report = load_pacientes(csv_path)

    assert len(df) == 2
    assert sorted(df["id_paciente"]) == ["P0001", "P0002"]
    assert report["filas_originales"] == 3
    assert report["filas_finales"] == 2
    assert report["duplicados_descartados"] == 1
    assert report["fechas_no_parseadas"] == 0
    assert report["nulos_por_columna"]["edad_paciente"] == 1


def test_load_signal_devuelve_columnas_esperadas(tmp_path):
    senales_dir = tmp_path / "senales"
    senales_dir.mkdir()
    (senales_dir / "P0001.csv").write_text("t_seg,ecg_mV\n0.0,-0.01\n0.004,0.02\n", encoding="utf-8")

    senal = load_signal("P0001", senales_dir)

    assert list(senal.columns) == ["t_seg", "ecg_mV"]
    assert len(senal) == 2
