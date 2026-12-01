"""Local Hugging Face hand-gesture dashboard. Run with python app.py."""

import io
import logging
import os
import threading
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("USE_TF", "0")
MODEL_ID = os.getenv("GESTURE_MODEL", "dima806/hand_gestures_image_detection")
app = FastAPI(title="Gesture Studio")
app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")
state = {"status": "idle", "error": None, "device": None, "labels": []}
state_lock = threading.Lock()
inference_lock = threading.Lock()
processor = None
model = None


def load_model():
    global processor, model
    try:
        import torch
        from transformers import AutoImageProcessor, AutoModelForImageClassification

        device = "cuda" if torch.cuda.is_available() else "cpu"
        loaded_processor = AutoImageProcessor.from_pretrained(MODEL_ID, use_fast=False)
        loaded_model = AutoModelForImageClassification.from_pretrained(
            MODEL_ID, use_safetensors=True
        ).to(device).eval()
        with state_lock:
            processor, model = loaded_processor, loaded_model
            state.update(status="ready", device=device,
                         labels=list(model.config.id2label.values()))
    except Exception:
        logging.exception("Model loading failed")
        with state_lock:
            state.update(status="error", error="Model could not load. Check your internet connection and terminal logs, then retry.")


@app.get("/")
def index():
    return FileResponse(ROOT / "static" / "index.html")


@app.get("/api/status")
def status():
    with state_lock:
        return {**state, "model_id": MODEL_ID}


@app.post("/api/load")
def start_loading():
    with state_lock:
        if state["status"] in ("idle", "error"):
            state.update(status="loading", error=None)
            threading.Thread(target=load_model, daemon=True).start()
        return {**state, "model_id": MODEL_ID}


@app.post("/api/predict")
async def predict(request: Request):
    with state_lock:
        if state["status"] != "ready":
            raise HTTPException(503, "Load the model before recognizing gestures.")
    if not inference_lock.acquire(blocking=False):
        raise HTTPException(429, "Recognizer is busy. Try the next frame.")
    try:
        # Bound reads even when the caller uses chunked transfer encoding.
        data = bytearray()
        async for chunk in request.stream():
            data.extend(chunk)
            if len(data) > 5 * 1024 * 1024:
                raise HTTPException(413, "Choose an image smaller than 5 MB.")
        try:
            with Image.open(io.BytesIO(data)) as source:
                if source.width * source.height > 16_000_000:
                    raise HTTPException(413, "Choose an image under 16 megapixels.")
                image = source.convert("RGB")
        except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
            raise HTTPException(400, "Please provide a valid JPEG, PNG, or WebP image.")
        # Run compute outside the event loop so status requests remain responsive.
        from starlette.concurrency import run_in_threadpool
        return await run_in_threadpool(classify, image)
    finally:
        inference_lock.release()


def classify(image):
    import torch

    started = time.perf_counter()
    inputs = processor(images=image, return_tensors="pt").to(state["device"])
    with torch.inference_mode():
        scores = model(**inputs).logits.softmax(dim=-1)[0]
    values, indices = scores.topk(min(5, scores.numel()))
    predictions = [
        {"label": model.config.id2label[index], "score": score}
        for score, index in zip(values.cpu().tolist(), indices.cpu().tolist())
    ]
    return {"predictions": predictions,
            "inference_ms": round((time.perf_counter() - started) * 1000, 1)}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
