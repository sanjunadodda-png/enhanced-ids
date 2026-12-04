"""FastAPI backend for the local React IDS dashboard."""

from __future__ import annotations

import json
import os
import re
from functools import lru_cache
from pathlib import Path
from uuid import uuid4

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

# Import the class so joblib can restore the fitted preprocessor object.
from enhanced_ids.preprocessing import MeanRangePreprocessor  # noqa: F401


ROOT = Path(__file__).resolve().parents[1]
OUTPUTS_DIR = ROOT / "outputs"
DOWNLOADS_DIR = OUTPUTS_DIR / "frontend_predictions"
FRONTEND_DIST = ROOT / "frontend" / "dist"
LABEL_NAMES = {"label", "class", "target", "attack"}
NORMAL_VALUES = {"normal", "benign", "0", "0.0", "false"}
IMAGE_NAMES = {"training_curves.png", "confusion_matrix.png", "shap_summary.png"}

app = FastAPI(title="Enhanced IDS API", docs_url="/api/docs")


def find_saved_run(run_id: str) -> Path:
    """Resolve a run name only when it is one of the actual saved output folders."""
    candidate = OUTPUTS_DIR / run_id
    if (
        Path(run_id).name != run_id
        or not candidate.is_dir()
        or not (candidate / "ids_model.keras").is_file()
        or not (candidate / "preprocessing.joblib").is_file()
    ):
        raise HTTPException(status_code=404, detail="Saved model run was not found.")
    return candidate


def available_runs() -> list[Path]:
    if not OUTPUTS_DIR.exists():
        return []
    return sorted(
        (
            folder
            for folder in OUTPUTS_DIR.iterdir()
            if folder.is_dir()
            and (folder / "ids_model.keras").is_file()
            and (folder / "preprocessing.joblib").is_file()
            and (folder / "metrics.json").is_file()
        ),
        key=lambda folder: folder.name,
        reverse=True,
    )


@lru_cache(maxsize=2)
def load_saved_model(run_id: str):
    # Load TensorFlow only when the user actually starts analyzing a file.
    # This keeps the dashboard and saved metrics quick to open.
    import tensorflow as tf

    tf.get_logger().setLevel("ERROR")
    folder = find_saved_run(run_id)
    model = tf.keras.models.load_model(folder / "ids_model.keras", compile=False)
    artifacts = joblib.load(folder / "preprocessing.joblib")
    return model, artifacts


def map_binary_labels(values: pd.Series) -> np.ndarray:
    return np.asarray(
        [
            0 if str(value).strip().lower().rstrip(".") in NORMAL_VALUES else 1
            for value in values
        ],
        dtype=np.int8,
    )


def predict_frame(
    frame: pd.DataFrame,
    model,
    artifacts: dict,
) -> tuple[pd.DataFrame, np.ndarray | None, np.ndarray]:
    frame = frame.copy()
    frame.columns = [str(column).strip() for column in frame.columns]
    frame = frame.loc[
        :, [not column.lower().startswith("unnamed:") for column in frame.columns]
    ]

    normalized_names = {str(column).strip().lower(): str(column) for column in frame.columns}
    label_column = next(
        (normalized_names[name] for name in LABEL_NAMES if name in normalized_names),
        None,
    )
    actual_labels = None
    if label_column is not None:
        actual_labels = map_binary_labels(frame[label_column])
        frame = frame.drop(columns=[label_column])

    preprocessor = artifacts["preprocessor"]
    feature_mask = np.asarray(artifacts["feature_mask"], dtype=bool)
    expected_columns = set(preprocessor.input_columns_)
    if len(expected_columns.intersection(frame.columns)) < max(
        5, int(0.5 * len(expected_columns))
    ):
        raise HTTPException(
            status_code=400,
            detail=(
                "This CSV does not contain enough of the model's feature columns. "
                "Upload a CICIDS MachineLearningCSV file."
            ),
        )
    if int(feature_mask.sum()) != int(model.input_shape[1]):
        raise HTTPException(
            status_code=500,
            detail="The saved model and preprocessing files do not match.",
        )

    probability_parts: list[np.ndarray] = []
    chunk_size = 20_000
    for start in range(0, len(frame), chunk_size):
        end = min(start + chunk_size, len(frame))
        prepared = preprocessor.transform(frame.iloc[start:end])[:, feature_mask]
        chunk_probabilities = model.predict(
            prepared[:, :, None],
            batch_size=512,
            verbose=0,
        ).reshape(-1)
        probability_parts.append(chunk_probabilities)

    if not probability_parts:
        raise HTTPException(status_code=400, detail="The uploaded CSV has no data rows.")

    probabilities = np.concatenate(probability_parts)
    predictions = (probabilities >= 0.5).astype(np.int8)
    output = frame.copy()
    output["Predicted class"] = np.where(predictions == 1, "Anomaly", "Normal")
    output["Anomaly probability"] = probabilities
    if actual_labels is not None:
        output["Actual class"] = np.where(actual_labels == 1, "Anomaly", "Normal")
    return output, actual_labels, predictions


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.get("/api/runs")
def list_runs():
    results = []
    for folder in available_runs():
        metrics = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
        results.append(
            {
                "id": folder.name,
                "metrics": metrics.get("metrics", {}),
                "rows_used": metrics.get("rows_used"),
                "features_used": metrics.get("features_after_mvo"),
                "epochs_completed": metrics.get("epochs_completed"),
                "created_at": metrics.get("created_at"),
                "selected_features": metrics.get("selected_features", []),
            }
        )
    return {"runs": results}


@app.get("/api/runs/{run_id}/image/{image_name}")
def run_image(run_id: str, image_name: str):
    folder = find_saved_run(run_id)
    if image_name not in IMAGE_NAMES:
        raise HTTPException(status_code=404, detail="Image was not found.")
    image_path = folder / image_name
    if not image_path.is_file():
        raise HTTPException(status_code=404, detail="This run has no saved image of that type.")
    return FileResponse(image_path)


@app.post("/api/predict")
def predict(
    run_id: str = Form(...),
    row_limit: int = Form(10_000),
    file: UploadFile = File(...),
):
    if not file.filename or Path(file.filename).suffix.lower() != ".csv":
        raise HTTPException(status_code=400, detail="Please upload a CSV file.")
    if row_limit < 0:
        raise HTTPException(status_code=400, detail="Row limit must be zero or greater.")

    find_saved_run(run_id)
    model, artifacts = load_saved_model(run_id)
    try:
        frame = pd.read_csv(
            file.file,
            low_memory=False,
            nrows=row_limit + 1 if row_limit > 0 else None,
        )
    except Exception as error:
        raise HTTPException(status_code=400, detail=f"Could not read the CSV: {error}") from error

    was_limited = row_limit > 0 and len(frame) > row_limit
    if was_limited:
        frame = frame.iloc[:row_limit].copy()

    output, actual_labels, predictions = predict_frame(frame, model, artifacts)
    counts = {
        "normal": int((predictions == 0).sum()),
        "anomaly": int((predictions == 1).sum()),
    }
    evaluation = None
    confusion = None
    if actual_labels is not None:
        matrix = confusion_matrix(actual_labels, predictions, labels=[0, 1])
        confusion = matrix.tolist()
        evaluation = {
            "accuracy": float(accuracy_score(actual_labels, predictions)),
            "precision": float(precision_score(actual_labels, predictions, zero_division=0)),
            "recall": float(recall_score(actual_labels, predictions, zero_division=0)),
            "f1": float(f1_score(actual_labels, predictions, zero_division=0)),
        }

    DOWNLOADS_DIR.mkdir(parents=True, exist_ok=True)
    download_id = uuid4().hex
    output.to_csv(DOWNLOADS_DIR / f"{download_id}.csv", index=False, encoding="utf-8-sig")
    preview = []
    for index, row in output.head(100).iterrows():
        item = {
            "row_number": int(index) + 1,
            "predicted_class": str(row["Predicted class"]),
            "anomaly_probability": float(row["Anomaly probability"]),
        }
        if actual_labels is not None:
            item["actual_class"] = str(row["Actual class"])
        preview.append(item)

    return {
        "filename": file.filename,
        "rows_analyzed": int(len(output)),
        "was_limited": was_limited,
        "counts": counts,
        "evaluation": evaluation,
        "confusion_matrix": confusion,
        "preview": preview,
        "download_url": f"/api/download/{download_id}",
    }


@app.get("/api/download/{download_id}")
def download_predictions(download_id: str):
    if not re.fullmatch(r"[a-f0-9]{32}", download_id):
        raise HTTPException(status_code=404, detail="Download was not found.")
    path = DOWNLOADS_DIR / f"{download_id}.csv"
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Download was not found.")
    return FileResponse(path, filename="ids_predictions.csv", media_type="text/csv")


if (FRONTEND_DIST / "assets").is_dir():
    app.mount("/assets", StaticFiles(directory=FRONTEND_DIST / "assets"), name="assets")


@app.get("/{full_path:path}", include_in_schema=False)
def serve_react_app(full_path: str = ""):
    index_file = FRONTEND_DIST / "index.html"
    if index_file.is_file():
        requested_file = FRONTEND_DIST / full_path
        if full_path and requested_file.is_file() and FRONTEND_DIST in requested_file.parents:
            return FileResponse(requested_file)
        return FileResponse(index_file)
    return HTMLResponse(
        "<h2>React frontend has not been built yet.</h2>"
        "<p>In a terminal, open the <code>frontend</code> folder and run "
        "<code>npm install</code>, then <code>npm run build</code>.</p>",
        status_code=503,
    )
