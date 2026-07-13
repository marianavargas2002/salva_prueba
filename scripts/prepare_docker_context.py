import shutil
import sqlite3
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ORIGEN = PROJECT_ROOT / "mlflow.db"
DESTINO = PROJECT_ROOT / "mlflow_docker.db"
PREFIJO_LOCAL = f"file:///{PROJECT_ROOT.as_posix()}"
PREFIJO_CONTENEDOR = "file:///app"

# MLflow guarda rutas absolutas de esta maquina en varias tablas; hay que
# reescribirlas para que apunten al WORKDIR del contenedor (/app), donde
# el Dockerfile copia mlruns/ en el mismo lugar relativo.
TABLAS_COLUMNAS = [
    ("experiments", "artifact_location"),
    ("runs", "artifact_uri"),
    ("logged_models", "artifact_location"),
]

shutil.copy(ORIGEN, DESTINO)

conn = sqlite3.connect(DESTINO)
cur = conn.cursor()
total = 0
for tabla, columna in TABLAS_COLUMNAS:
    cur.execute(
        f"UPDATE {tabla} SET {columna} = REPLACE({columna}, ?, ?) WHERE {columna} LIKE ?",
        (PREFIJO_LOCAL, PREFIJO_CONTENEDOR, f"{PREFIJO_LOCAL}%"),
    )
    total += cur.rowcount
    print(f"{tabla}.{columna}: {cur.rowcount} filas actualizadas")
conn.commit()
conn.close()

print(f"\nListo: {DESTINO.name} generado con rutas apuntando a {PREFIJO_CONTENEDOR} ({total} filas en total).")
