from fastapi import APIRouter, UploadFile
from app.core.data_store import new_dataset_id, save_csv, get_csv_path
from io import BytesIO
import pandas as pd
from app.schemas.preprocess import PreprocessPlan, ColumnPlan
from app.core.preprocessor import Preprocessor
import uuid
import joblib
from pathlib import Path

router = APIRouter()
ARTIFACT_DIR = Path("artifacts")
ARTIFACT_DIR.mkdir(exist_ok=True)

@router.post("/upload")
def upload_file(uploadFile: UploadFile):

    contents = uploadFile.file.read()
    try:
        df = pd.read_csv(BytesIO(contents))

    except Exception as e:
        raise ValueError(f"Invalid CSV Error: {e}")
    
    if df.empty:
        raise ValueError("Uploaded CSV is empty.")
    dataset_id = new_dataset_id()
    save_csv(dataset_id, contents)
    
    
    return {
        "ok": True,
        "dataset_id": dataset_id,
        "filename": uploadFile.filename,
        "n_rows": int(df.shape[0]),
        "n_cols": int(df.shape[1]),
        "columns": list(df.columns),
    }

@router.post("/preprocess/fit")
def fit_preprocessing(plan: PreprocessPlan):
    path = get_csv_path(plan.dataset_id)
    df = pd.read_csv(path)

    preprocessor = Preprocessor(plan)
    preprocessor.fit(df)

    preprocess_id = str(uuid.uuid4())
    joblib.dump(preprocessor, ARTIFACT_DIR / f"{preprocess_id}.joblib")

    return {"preprocess_id": preprocess_id}

@router.post("/preprocess/transform")
def transform_data(preprocess_id: str, dataset_id: str):
    preprocessor: Preprocessor = joblib.load(ARTIFACT_DIR / f"{preprocess_id}.joblib")

    path = get_csv_path(dataset_id)
    df = pd.read_csv(path)

    X = preprocessor.transform(df)

    preview = X[:5].tolist() 
    return {
        "shape": [X.shape[0], X.shape[1]],
        "preview_rows": preview,
        "feature_names": preprocessor.feature_names(),
    }