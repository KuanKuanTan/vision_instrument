from __future__ import annotations

from dataclasses import dataclass
from math import hypot
from pathlib import Path

import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision


MODEL_PATH = Path("models") / "hand_landmarker.task"


@dataclass
class GesturePrediction:
    label: int
    confidence: float


def landmark_distance(a, b) -> float:
    return hypot(a.x - b.x, a.y - b.y)


def is_finger_open(landmarks, tip_idx: int, pip_idx: int, margin: float = 0.02) -> bool:
    return landmarks[tip_idx].y < landmarks[pip_idx].y - margin


def normalize_handedness_label(handedness_label: str) -> str:
    # The current app pipeline mirrors the webcam frame before splitting it
    # into left/right crops, so MediaPipe handedness arrives flipped here.
    return "Left" if handedness_label == "Right" else "Right"


def is_thumb_open(landmarks, handedness_label: str, margin: float = 0.015) -> bool:
    thumb_tip = landmarks[4]
    thumb_ip = landmarks[3]
    if handedness_label == "Right":
        return thumb_tip.x < thumb_ip.x - margin
    return thumb_tip.x > thumb_ip.x + margin


def classify_digit(landmarks, handedness_label: str) -> GesturePrediction | None:
    thumb_open = is_thumb_open(landmarks, handedness_label)
    index_open = is_finger_open(landmarks, 8, 6, margin=0.015)
    middle_open = is_finger_open(landmarks, 12, 10, margin=0.015)
    ring_open = is_finger_open(landmarks, 16, 14, margin=0.012)
    pinky_open = is_finger_open(landmarks, 20, 18, margin=0.01)

    palm_scale = max(
        landmark_distance(landmarks[0], landmarks[9]),
        landmark_distance(landmarks[5], landmarks[17]),
        1e-6,
    )
    thumb_index_distance = landmark_distance(landmarks[4], landmarks[8])
    thumb_middle_distance = landmark_distance(landmarks[4], landmarks[12])
    thumb_base_distance = landmark_distance(landmarks[4], landmarks[2])
    thumb_near_palm = thumb_base_distance < palm_scale * 0.34
    thumb_far_from_pair = (
        thumb_index_distance > palm_scale * 0.42 and thumb_middle_distance > palm_scale * 0.44
    )

    if index_open and not middle_open and not ring_open and not pinky_open and not thumb_open:
        return GesturePrediction(label=1, confidence=0.92)
    if index_open and middle_open and not ring_open and not pinky_open and not thumb_open:
        return GesturePrediction(label=2, confidence=0.92)
    if (
        index_open
        and middle_open
        and ring_open
        and not pinky_open
        and (not thumb_open or thumb_near_palm)
    ):
        return GesturePrediction(label=3, confidence=0.88)
    if index_open and middle_open and ring_open and pinky_open and (not thumb_open or thumb_near_palm):
        return GesturePrediction(label=4, confidence=0.92)
    if thumb_open and index_open and middle_open and ring_open and pinky_open:
        return GesturePrediction(label=5, confidence=0.94)
    if thumb_open and pinky_open and not index_open and not middle_open and not ring_open:
        return GesturePrediction(label=6, confidence=0.9)
    if (
        thumb_open
        and
        index_open
        and not middle_open
        and not ring_open
        and not pinky_open
    ):
        return GesturePrediction(label=7, confidence=0.87)
    return None


class MediaPipeGestureRecognizer:
    def __init__(self, model_path: str | Path = MODEL_PATH) -> None:
        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(f"Missing MediaPipe model: {model_path}")

        base_options = mp_python.BaseOptions(model_asset_path=str(model_path))
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.IMAGE,
            num_hands=1,
            min_hand_detection_confidence=0.35,
            min_hand_presence_confidence=0.35,
            min_tracking_confidence=0.35,
        )
        self.landmarker = vision.HandLandmarker.create_from_options(options)

    def predict(self, image: np.ndarray) -> GesturePrediction:
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image)
        result = self.landmarker.detect(mp_image)
        if not result.hand_landmarks or not result.handedness:
            raise ValueError("No hand detected.")

        landmarks = result.hand_landmarks[0]
        handedness_label = normalize_handedness_label(result.handedness[0][0].category_name)
        prediction = classify_digit(landmarks, handedness_label)
        if prediction is None:
            raise ValueError("Gesture did not match labels 1-7.")
        return prediction
