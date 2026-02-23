import pandas as pd
from fastapi import UploadFile
from io import BytesIO
import uuid
from pathlib import Path

TMP_DIR = Path("tempdata")
TMP_DIR.mkdir(exist_ok=True)


def new_dataset_id() -> str:
    return uuid.uuid4().hex

def save_csv(dataset_id: str, contents: bytes) -> Path:
    path = TMP_DIR / f"{dataset_id}.csv"
    path.write_bytes(contents)
    return path

def get_csv_path(dataset_id: str) -> Path:
    path = TMP_DIR / f"{dataset_id}.csv"
    if not path.exists():
        raise ValueError("Dataset not found.")
    return path

def delete_csv(dataset_id: str):
    path = TMP_DIR / f"{dataset_id}.csv"
    if path.exists():
        path.unlink()

