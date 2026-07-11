import os
from pathlib import Path

from dotenv import load_dotenv
from google.cloud import storage

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CREDENTIALS_PATH = os.environ.get(
    "GOOGLE_APPLICATION_CREDENTIALS", str(PROJECT_ROOT / "credentials" / "service_account.json")
)
BUCKET_NAME = os.environ["GCS_BUCKET_NAME"]
LOCAL_ROOT = PROJECT_ROOT / "data" / "raw" / "dataset_prueba_tecnica"
DEST_PREFIX = "dataset_prueba_tecnica"

client = storage.Client.from_service_account_json(CREDENTIALS_PATH)
bucket = client.bucket(BUCKET_NAME)

uploaded = 0
for local_path in LOCAL_ROOT.rglob("*"):
    if local_path.is_dir():
        continue
    rel_path = local_path.relative_to(LOCAL_ROOT).as_posix()
    blob_name = f"{DEST_PREFIX}/{rel_path}"
    bucket.blob(blob_name).upload_from_filename(str(local_path))
    uploaded += 1
    print(f"OK  {rel_path} -> gs://{BUCKET_NAME}/{blob_name}")

print(f"\nTotal archivos subidos: {uploaded}")
