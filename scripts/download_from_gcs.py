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
SRC_PREFIX = "dataset_prueba_tecnica/"

client = storage.Client.from_service_account_json(CREDENTIALS_PATH)
bucket = client.bucket(BUCKET_NAME)

downloaded = 0
skipped = 0
for blob in client.list_blobs(BUCKET_NAME, prefix=SRC_PREFIX):
    rel_path = blob.name[len(SRC_PREFIX):]
    if not rel_path:
        continue
    local_path = LOCAL_ROOT / rel_path
    if local_path.exists() and local_path.stat().st_size == blob.size:
        skipped += 1
        continue
    local_path.parent.mkdir(parents=True, exist_ok=True)
    blob.download_to_filename(str(local_path))
    downloaded += 1
    print(f"OK  gs://{BUCKET_NAME}/{blob.name} -> {rel_path}")

print(f"\nDescargados: {downloaded}  |  Ya presentes (omitidos): {skipped}")
