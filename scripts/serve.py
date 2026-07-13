import os
import sys
from pathlib import Path

import uvicorn
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

load_dotenv()

# API_HOST=0.0.0.0 dentro de un contenedor (ver Dockerfile); por defecto
# solo accesible localmente.
HOST = os.environ.get("API_HOST", "127.0.0.1")
PORT = int(os.environ.get("API_PORT", "8000"))

if __name__ == "__main__":
    uvicorn.run("salva_ecg.api:app", host=HOST, port=PORT)
