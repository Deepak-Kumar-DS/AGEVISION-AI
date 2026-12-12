# AGEVISION AI

Industry-oriented facial age-estimation web application using FastAPI, OpenCV, DeepFace (pre-trained estimator), and an optional custom PyTorch model.

> Age is an uncertain visual estimate, not a person's verified or actual age. Do not use this prototype for eligibility, identity verification, employment, lending, policing, or other consequential decisions.

## Features
- Image upload with consent confirmation
- Face detection and per-face age estimation
- Pre-trained DeepFace age estimator
- Optional custom PyTorch ResNet18 age model trained on UTKFace
- Hybrid estimate when both models are available
- Prediction range, age band, model agreement, and transparent model status
- No image persistence by default; uploads are processed in memory
- FastAPI API and Swagger docs

## Requirements
- Python 3.10–3.12 recommended
- Windows 10/11, macOS, or Linux
- 8 GB RAM recommended; CPU inference works, GPU is optional

## Run on Windows PowerShell
```powershell
cd "C:\Users\YOUR_USERNAME\.vscode\vs code\AGEVISION_AI"
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
uvicorn app.main:app --reload
```
Open http://127.0.0.1:8000

If PowerShell blocks activation:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

## Run on Ubuntu / WSL
```bash
cd "/mnt/c/Users/YOUR_USERNAME/.vscode/vs code/AGEVISION_AI"
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

## Pre-trained model
DeepFace downloads its age-model weights on first analysis. The first prediction can take longer and requires internet access. The app does not invent a result if model inference is unavailable; it returns a clear error.

## Custom model training (optional)
1. Download the UTKFace dataset from its official project/repository source and review its license/terms.
2. Extract images into `data/UTKFace/`. Filenames should follow the common `age_gender_race_date.jpg` convention.
3. Install training dependencies (already listed in requirements).
4. Run:
```bash
python -m training.train_utkface --data-dir data/UTKFace --epochs 15 --batch-size 32
```
5. The trained checkpoint is saved to `models/custom_age_resnet18.pt`.
6. Restart the API. Hybrid mode will use the custom model when that checkpoint is present.

The training script uses a deterministic train/validation split and reports validation MAE. Dataset performance and demographic representation should be assessed before any real deployment.

## API
- `GET /api/health` – dependency/model readiness
- `POST /api/analyze` – multipart image upload, form field `consent=true`
- `GET /docs` – interactive Swagger docs

## Configuration
See `.env.example`. `HYBRID_WEIGHT_PRETRAINED` controls the blend when both estimates exist (default 0.5).

## Important limitations
- Facial appearance is not a reliable measure of chronological age.
- Prediction errors vary across age ranges, lighting, image quality, and demographic groups.
- The model may perform poorly on children, older adults, and underrepresented populations.
- Never interpret the displayed uncertainty interval as a statistically calibrated confidence interval.
- Obtain explicit consent before processing another person's face. Do not upload sensitive or non-consensual images.
- This starter project does not include a production security review, authentication, rate limiting, or a calibrated fairness audit.
