from __future__ import annotations

import base64
import io
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from PIL import Image

from model import GESTURE_LABELS, decode_prediction, load_model


QUALITIES = {
    1: "",
    2: "m",
    3: "7",
    4: "maj7",
    5: "sus4",
    6: "dim",
    7: "aug",
}

KEYS = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
INSTRUMENTS = ["Piano", "Organ", "Guitar", "EPiano", "Pad"]
NOTE_NAMES = KEYS
MAJOR_SCALE = [0, 2, 4, 5, 7, 9, 11]
CHORD_INTERVALS = {
    "": [0, 4, 7],
    "m": [0, 3, 7],
    "7": [0, 4, 7, 10],
    "maj7": [0, 4, 7, 11],
    "sus4": [0, 5, 7],
    "dim": [0, 3, 6],
    "aug": [0, 4, 8],
}


@dataclass
class HandPrediction:
    label: int
    confidence: float


class PredictRequest(BaseModel):
    left_image: str
    right_image: str
    key: str
    instrument: str
    left_override: str = "Auto"
    right_override: str = "Auto"


MODEL_PATH = Path("models") / "gesture_cnn.pt"
MODEL, HAS_WEIGHTS = load_model(MODEL_PATH)
STATIC_VERSION = str(
    int(
        max(
            Path("static/app.css").stat().st_mtime,
            Path("static/app.js").stat().st_mtime,
        )
    )
)

app = FastAPI(title="Vision Instrument")
app.mount("/static", StaticFiles(directory="static"), name="static")


def decode_data_url(data_url: str) -> np.ndarray:
    if "," not in data_url:
        raise ValueError("Invalid image payload.")
    encoded = data_url.split(",", 1)[1]
    image_bytes = base64.b64decode(encoded)
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    return np.asarray(image, dtype=np.uint8)


def preprocess_image(image: np.ndarray) -> torch.Tensor:
    pil = Image.fromarray(image).convert("L").resize((64, 64))
    normalized = np.asarray(pil, dtype=np.float32) / 255.0
    normalized = (normalized - 0.5) / 0.5
    return torch.from_numpy(normalized).unsqueeze(0).unsqueeze(0)


def predict_hand_sign(image: np.ndarray, side: str) -> HandPrediction:
    if not HAS_WEIGHTS:
        raise FileNotFoundError(f"Missing CNN weights: {MODEL_PATH}")

    tensor = preprocess_image(image)
    with torch.no_grad():
        logits = MODEL(tensor)
        label, confidence = decode_prediction(logits, GESTURE_LABELS)
    return HandPrediction(label=int(label), confidence=float(confidence))


def note_to_midi(key: str, degree: int) -> int:
    tonic = KEYS.index(key)
    semitone = tonic + MAJOR_SCALE[degree - 1]
    return 60 + semitone


def build_chord_name(key: str, degree: int, quality: str) -> str:
    root_name = NOTE_NAMES[(KEYS.index(key) + MAJOR_SCALE[degree - 1]) % 12]
    return f"{root_name}{quality}"


def build_chord_midi_notes(root_midi: int, quality: str) -> list[int]:
    return [root_midi + interval for interval in CHORD_INTERVALS[quality]]


@app.get("/", response_class=HTMLResponse)
def home() -> str:
    template = Path("templates/index.html").read_text(encoding="utf-8")
    return (
        template.replace("__APP_MODE__", "cnn")
        .replace("__ASSET_VERSION__", STATIC_VERSION)
    )


@app.post("/predict")
def predict(payload: PredictRequest) -> dict[str, object]:
    try:
        if payload.key not in KEYS:
            raise ValueError("Invalid key.")
        if payload.instrument not in INSTRUMENTS:
            raise ValueError("Invalid instrument.")

        left_image = decode_data_url(payload.left_image)
        right_image = decode_data_url(payload.right_image)
        left_pred = predict_hand_sign(left_image, "left")
        right_pred = predict_hand_sign(right_image, "right")

        left_value = int(payload.left_override) if payload.left_override != "Auto" else left_pred.label
        right_value = int(payload.right_override) if payload.right_override != "Auto" else right_pred.label

        quality = QUALITIES[right_value]
        chord_name = build_chord_name(payload.key, left_value, quality)
        root_midi = note_to_midi(payload.key, left_value)
        midi_notes = build_chord_midi_notes(root_midi, quality)

        return {
            "summary": (
                f"左手和弦級數: {left_value} (cnn {left_pred.confidence:.2f})\n"
                f"右手代號編號: {right_value} -> {quality or 'major'} (cnn {right_pred.confidence:.2f})\n"
                f"目前調性: {payload.key} major\n"
                f"目前樂器: {payload.instrument}\n"
                f"目前和弦: {chord_name}"
            ),
            "chord_name": chord_name,
            "instrument": payload.instrument,
            "left_value": left_value,
            "right_value": right_value,
            "midi_notes": midi_notes,
        }
    except FileNotFoundError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("cnn_app:app", host="127.0.0.1", port=8000, reload=False)
