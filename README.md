# Vision Instrument

This project recognizes hand signs and uses them to build chords for a simple music interface.

It now includes two recognition paths:

- `app.py`: MediaPipe landmark-based version
- `cnn_app.py`: CNN-based version

## Project structure

```text
vision-instrument/
  app.py
  cnn_app.py
  capture_dataset.py
  mediapipe_gesture.py
  model.py
  train_cnn.py
  shrink_dataset.py
  requirements.txt
  dataset/
  dataset_small/
  models/
```

## Labels

- Left hand: scale degree `1-7`
- Right hand: chord quality `1-7`

Right-hand mapping:

- `1` = `major`
- `2` = `m`
- `3` = `7`
- `4` = `maj7`
- `5` = `sus4`
- `6` = `dim`
- `7` = `aug`

## Instruments

- `Piano`: brighter struck-key synth
- `Organ`: layered sine harmonics with sustained body
- `Guitar`: short plucked envelope
- `EPiano`: softer electric-piano style tone
- `Pad`: slow ambient synth pad

## Install

```bash
pip install -r requirements.txt
```

## Capture dataset

```bash
python capture_dataset.py --backend dshow
```

Keys:

- `1-7`: switch current label
- `space`: start or stop recording
- `c`: clear current label folder
- `q`: quit

## Build smaller dataset

Generate a compact training set from the original dataset:

```bash
python shrink_dataset.py --input dataset --output dataset_small --width 64 --height 64 --format jpg --quality 75
```

## Train locally

```bash
python train_cnn.py --data-dir dataset_small --output models/gesture_cnn.pt
```

## Run the app

```bash
python app.py
```

Open `http://127.0.0.1:8000`

## Run the CNN version

```bash
python cnn_app.py
```

Open `http://127.0.0.1:8000`

## Train on Colab

```python
!git clone https://github.com/KuanKuanTan/vision_instrument.git
%cd vision_instrument
!pip install -r requirements.txt
!python train_cnn.py --data-dir dataset_small --output models/gesture_cnn.pt
```

## GitHub notes

- Commit `dataset_small/` for GitHub and Colab
- Keep the original `dataset/` locally only
- Do not commit `__pycache__/`
- Do not commit `.vscode/`
