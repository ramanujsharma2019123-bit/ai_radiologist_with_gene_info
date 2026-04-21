# NeuroScan AI

Multi-modality medical image analysis prototype with FastAPI endpoints for:
- Chest X-ray
- Brain MRI
- Ultrasound

## Project Structure

- `app.py`: FastAPI backend with `/predict`, `/predict-mri`, `/predict-ultrasound`
- `train.py`: X-ray training
- `train_mri.py`: MRI training
- `train_ultrasound.py`: Ultrasound training
- `predict.py`, `predict_mri.py`, `predict_ultrasound.py`: CLI inference

## Setup

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

## Train Models

```bash
python train.py
python train_mri.py
python train_ultrasound.py
```

Expected output files:
- `models/xray_model.pth`
- `models/mri_model.pth`
- `models/ultra_model.pth`

## Run API

```bash
python app.py
```

API docs: `http://127.0.0.1:8000/docs`

## Test

```bash
pytest -q
```

## Safety Notice

This repository is a research prototype and not approved for clinical diagnosis.
All outputs must be reviewed by qualified medical professionals.
