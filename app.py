from __future__ import annotations

import base64
import io
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from PIL import Image

from mediapipe_gesture import MediaPipeGestureRecognizer


QUALITIES = {
    1: "",
    2: "m",
    3: "7",
    4: "maj7",
    5: "sus4",
    6: "dim",
    7: "V6",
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


RECOGNIZER = MediaPipeGestureRecognizer()
STATIC_VERSION = str(
    int(
        max(
            Path("static/app.css").stat().st_mtime,
            Path("static/app.js").stat().st_mtime,
        )
    )
)

app = FastAPI(title="Vision Instrument MediaPipe")
app.mount("/static", StaticFiles(directory="static"), name="static")


def decode_data_url(data_url: str) -> np.ndarray:
    if "," not in data_url:
        raise ValueError("Invalid image payload.")
    encoded = data_url.split(",", 1)[1]
    image_bytes = base64.b64decode(encoded)
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    return np.asarray(image, dtype=np.uint8)


def predict_hand_sign(image: np.ndarray) -> HandPrediction:
    prediction = RECOGNIZER.predict(image)
    return HandPrediction(label=int(prediction.label), confidence=float(prediction.confidence))


def try_predict_hand_sign(image: np.ndarray) -> tuple[HandPrediction | None, str | None]:
    try:
        return predict_hand_sign(image), None
    except Exception as exc:
        return None, str(exc)


def note_to_midi(key: str, degree: int) -> int:
    tonic = KEYS.index(key)
    semitone = tonic + MAJOR_SCALE[degree - 1]
    return 60 + semitone


def build_chord_name(key: str, degree: int, quality: str) -> str:
    root_name = NOTE_NAMES[(KEYS.index(key) + MAJOR_SCALE[degree - 1]) % 12]
    return f"{root_name}{quality}"


def build_chord_midi_notes(root_midi: int, quality: str) -> list[int]:
    return [root_midi + interval for interval in CHORD_INTERVALS[quality]]


def build_v6_chord(key: str) -> tuple[str, list[int]]:
    dominant_index = (KEYS.index(key) + MAJOR_SCALE[4]) % 12
    third_index = (dominant_index + 4) % 12
    fifth_index = (dominant_index + 7) % 12
    chord_name = f"{NOTE_NAMES[dominant_index]}/{NOTE_NAMES[third_index]}"
    midi_notes = [60 + third_index, 60 + fifth_index, 72 + dominant_index]
    return chord_name, midi_notes


@app.get("/", response_class=HTMLResponse)
def home() -> str:
    template = Path("templates/index.html").read_text(encoding="utf-8")
    return template.replace("__ASSET_VERSION__", STATIC_VERSION)


@app.post("/predict")
def predict(payload: PredictRequest) -> dict[str, object]:
    try:
        if payload.key not in KEYS:
            raise ValueError("Invalid key.")
        if payload.instrument not in INSTRUMENTS:
            raise ValueError("Invalid instrument.")

        left_image = decode_data_url(payload.left_image)
        right_image = decode_data_url(payload.right_image)
        left_pred, left_error = try_predict_hand_sign(left_image)
        right_pred, right_error = try_predict_hand_sign(right_image)

        left_value = int(payload.left_override) if payload.left_override != "Auto" else (
            left_pred.label if left_pred else None
        )
        right_value = int(payload.right_override) if payload.right_override != "Auto" else (
            right_pred.label if right_pred else None
        )

        chord_name = "--"
        midi_notes: list[int] = []
        can_build_chord = left_value is not None and right_value is not None
        if can_build_chord:
            quality = QUALITIES[right_value]
            if quality == "V6":
                chord_name, midi_notes = build_v6_chord(payload.key)
            else:
                chord_name = build_chord_name(payload.key, left_value, quality)
                root_midi = note_to_midi(payload.key, left_value)
                midi_notes = build_chord_midi_notes(root_midi, quality)
        else:
            quality = ""

        left_confidence_text = f" (mp {left_pred.confidence:.2f})" if left_pred else ""
        right_quality_text = f" -> {quality or 'major'}" if right_value is not None else ""
        right_confidence_text = f" (mp {right_pred.confidence:.2f})" if right_pred else ""
        left_status_text = left_error or "ok"
        right_status_text = right_error or "ok"

        return {
            "summary": (
                f"Left degree: {left_value if left_value is not None else '--'}"
                f"{left_confidence_text}\n"
                f"Right quality: {right_value if right_value is not None else '--'}"
                f"{right_quality_text}{right_confidence_text}\n"
                f"Key: {payload.key} major\n"
                f"Instrument: {payload.instrument}\n"
                f"Chord: {chord_name}\n"
                f"Left status: {left_status_text}\n"
                f"Right status: {right_status_text}"
            ),
            "chord_name": chord_name,
            "instrument": payload.instrument,
            "left_value": left_value,
            "right_value": right_value,
            "midi_notes": midi_notes,
            "ready": can_build_chord,
        }
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=False)
