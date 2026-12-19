"""FastAPI app: one POST /predict and the page served at /."""

from __future__ import annotations

import io
import os
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError

from src.predict import DISCLAIMER, Predictor, to_data_url

STATIC_DIR = Path(__file__).resolve().parent / "static"
CHECKPOINT = Path(os.environ.get("DERMASCAN_CHECKPOINT", "checkpoints/resnet18_ham10000.pt"))

app = FastAPI(title="DermaScan", version="1.0", description="Benign or malignant, with Grad-CAM.")


@lru_cache(maxsize=1)
def get_predictor() -> Predictor:
    """Load the checkpoint once; a missing checkpoint is a setup error, not a prediction."""
    if not CHECKPOINT.exists():
        raise FileNotFoundError(f"No checkpoint at {CHECKPOINT}. Train one with python -m src.train.")
    return Predictor(CHECKPOINT)


@app.post("/predict")
async def predict(file: UploadFile = File(...)) -> dict:
    """Answer one uploaded image: benign or malignant, score, sentence, heat map."""
    try:
        predictor = get_predictor()
    except FileNotFoundError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    payload = await file.read()
    try:
        image = Image.open(io.BytesIO(payload)).convert("RGB")
    except (UnidentifiedImageError, OSError) as error:
        raise HTTPException(status_code=400, detail="That file is not an image the server can read.") from error
    prediction = predictor.predict(image)
    return {
        "answer": prediction.answer,
        "score": prediction.score,
        "threshold": prediction.threshold,
        "explanation": prediction.explanation,
        "heatmap": to_data_url(prediction.overlay),
        "disclaimer": DISCLAIMER,
    }


# Mounted last so POST /predict wins; html=True serves the page at /.
app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")
