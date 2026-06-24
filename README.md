# Vision Instrument

This project uses MediaPipe hand landmarks to recognize left-hand and right-hand gestures and turn them into live chords in the browser.

## Project Structure

```text
vision-instrument/
  app.py
  mediapipe_gesture.py
  requirements.txt
  models/
    hand_landmarker.task
  static/
    app.css
    app.js
  templates/
    index.html
```

## Gesture Mapping

- Left hand: scale degree `1-7`
- Right hand: chord type `1-7`

Right-hand mapping:

- `1` = `major`
- `2` = `m`
- `3` = `7`
- `4` = `maj7`
- `5` = `sus4`
- `6` = `dim`
- `7` = `V6`

## Instruments

- `鋼琴`
- `管風琴`
- `吉他`
- `電鋼琴`
- `合成鋪底`

## Install

```bash
pip install -r requirements.txt
```

## Run

```bash
python app.py
```

Open `http://127.0.0.1:8000`
