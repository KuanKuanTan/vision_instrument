from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Capture hand-sign dataset from webcam.")
    parser.add_argument("--output-root", type=Path, default=Path("dataset"))
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--interval", type=int, default=3, help="Save one frame every N frames while recording.")
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument(
        "--backend",
        choices=["auto", "dshow", "msmf", "any"],
        default="auto",
        help="Camera backend on Windows. 'auto' tries dshow first.",
    )
    return parser.parse_args()


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def clear_label_folder(folder: Path) -> int:
    removed = 0
    if folder.exists():
        for file in folder.glob("*"):
            if not file.is_file():
                continue
            file.unlink()
            removed += 1
    return removed


def draw_overlay(frame, label: str, recording: bool, saved_count: int) -> None:
    lines = [
        "Vision Instrument Dataset Capture",
        f"label: {label}",
        f"recording: {'ON' if recording else 'OFF'}",
        f"saved: {saved_count}",
        "keys: 1-7 label, space record, c clear, q quit",
    ]
    y = 34
    for idx, line in enumerate(lines):
        scale = 0.9 if idx == 0 else 0.7
        cv2.putText(frame, line, (18, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 2, cv2.LINE_AA)
        y += 36


def backend_candidates(backend: str) -> list[tuple[str, int | None]]:
    if backend == "dshow":
        return [("dshow", cv2.CAP_DSHOW)]
    if backend == "msmf":
        return [("msmf", cv2.CAP_MSMF)]
    if backend == "any":
        return [("any", None)]
    return [("dshow", cv2.CAP_DSHOW), ("any", None), ("msmf", cv2.CAP_MSMF)]


def open_camera(camera_index: int, width: int, height: int, backend: str) -> tuple[cv2.VideoCapture, str]:
    errors: list[str] = []

    for backend_name, backend_flag in backend_candidates(backend):
        cap = cv2.VideoCapture(camera_index, backend_flag) if backend_flag is not None else cv2.VideoCapture(camera_index)
        if not cap.isOpened():
            errors.append(f"{backend_name}: open failed")
            cap.release()
            continue

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        for _ in range(15):
            ok, frame = cap.read()
            if ok and frame is not None and frame.size > 0:
                return cap, backend_name
            time.sleep(0.05)

        errors.append(f"{backend_name}: opened but no frames")
        cap.release()

    joined = "; ".join(errors)
    raise RuntimeError(
        "Cannot read webcam frames. "
        f"Tried backends: {joined}. "
        "Close other apps using the camera, then retry with --backend dshow."
    )


def main() -> None:
    args = parse_args()
    cap, backend_name = open_camera(args.camera, args.width, args.height, args.backend)

    label = "1"
    recording = False
    frame_index = 0
    saved_count = 0

    print(f"Camera backend: {backend_name}")
    print("Keys: 1-7 label, space record, c clear current folder, q quit.")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError(
                    "Failed to read webcam frame. "
                    "The camera may have been disconnected or taken by another app."
                )

            frame = cv2.flip(frame, 1)
            preview = frame.copy()
            shade = preview.copy()
            cv2.rectangle(shade, (0, 0), (preview.shape[1], 170), (0, 0, 0), -1)
            preview = cv2.addWeighted(shade, 0.55, preview, 0.45, 0)
            draw_overlay(preview, label, recording, saved_count)
            cv2.imshow("dataset-capture", preview)

            if recording and frame_index % max(1, args.interval) == 0:
                folder = args.output_root / label
                ensure_dir(folder)
                filename = folder / f"{int(time.time() * 1000)}_{saved_count:05d}.jpg"
                cv2.imwrite(str(filename), frame)
                saved_count += 1

            frame_index += 1
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord(" "):
                recording = not recording
            if key in [ord(str(i)) for i in range(1, 8)]:
                label = chr(key)
            if key == ord("c"):
                removed = clear_label_folder(args.output_root / label)
                saved_count = 0
                print(f"Cleared {removed} files from {label}")
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
