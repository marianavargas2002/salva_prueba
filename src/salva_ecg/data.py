from pathlib import Path

import pandas as pd

FECHA_FORMATS = ["%Y-%m-%d", "%d/%m/%Y", "%B %d, %Y"]


def parse_fecha_registro(serie: pd.Series) -> pd.Series:
    parsed = pd.Series(pd.NaT, index=serie.index, dtype="datetime64[ns]")
    remaining = serie.notna()
    for fmt in FECHA_FORMATS:
        attempt = pd.to_datetime(serie[remaining], format=fmt, errors="coerce")
        parsed.loc[remaining] = attempt
        remaining = parsed.isna() & serie.notna()
    return parsed


def load_pacientes(path: str | Path) -> tuple[pd.DataFrame, dict]:
    df = pd.read_csv(path)
    n_raw = len(df)

    df["fecha_registro"] = parse_fecha_registro(df["fecha_registro"])
    n_fechas_no_parseadas = df["fecha_registro"].isna().sum()

    df = df.sort_values("id_paciente", kind="stable")
    n_duplicados = df["id_paciente"].duplicated(keep="first").sum()
    df = df.drop_duplicates(subset="id_paciente", keep="first").reset_index(drop=True)

    report = {
        "filas_originales": n_raw,
        "filas_finales": len(df),
        "duplicados_descartados": int(n_duplicados),
        "fechas_no_parseadas": int(n_fechas_no_parseadas),
        "nulos_por_columna": df.isna().sum().to_dict(),
    }
    return df, report


def load_signal(patient_id: str, senales_dir: str | Path) -> pd.DataFrame:
    path = Path(senales_dir) / f"{patient_id}.csv"
    return pd.read_csv(path)
