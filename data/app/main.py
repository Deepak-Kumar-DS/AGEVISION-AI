from pathlib import Path
import os
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from dotenv import load_dotenv
from app.services.estimator import AgeEstimator, ImageError, ModelUnavailable

load_dotenv()
BASE_DIR = Path(__file__).resolve().parent
MAX_UPLOAD = int(os.getenv("MAX_UPLOAD_MB", "8")) * 1024 * 1024

app = FastAPI(title="AGEVISION AI", version="1.0.0",
              description="Consent-based facial age estimation demo.")
app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")
estimator = AgeEstimator()

@app.get("/", response_class=HTMLResponse)
async def home():
    return (BASE_DIR / "static" / "index.html").read_text(encoding="utf-8")

@app.get("/api/health")
async def health():
    return estimator.health()

@app.post("/api/analyze")
async def analyze(image: UploadFile = File(...), consent: bool = Form(False)):
    if not consent:
        raise HTTPException(400, "Please confirm that you have permission to analyze this image.")
    if image.content_type not in {"image/jpeg", "image/png", "image/webp"}:
        raise HTTPException(415, "Upload a JPG, PNG, or WEBP image.")
    raw = await image.read(MAX_UPLOAD + 1)
    if len(raw) > MAX_UPLOAD:
        raise HTTPException(413, f"Image exceeds the {MAX_UPLOAD // (1024*1024)} MB limit.")
    if not raw:
        raise HTTPException(400, "The uploaded image is empty.")
    try:
        return estimator.analyze(raw)
    except ImageError as exc:
        raise HTTPException(422, str(exc))
    except ModelUnavailable as exc:
        raise HTTPException(503, str(exc))
