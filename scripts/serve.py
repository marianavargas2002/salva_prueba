import sys
from pathlib import Path

import uvicorn
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

load_dotenv()

if __name__ == "__main__":
    uvicorn.run("salva_ecg.api:app", host="127.0.0.1", port=8000)
