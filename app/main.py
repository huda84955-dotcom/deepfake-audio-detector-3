import os
import sys

# Add Homebrew's bin directory to PATH for FFmpeg
os.environ["PATH"] = "/opt/homebrew/bin:" + os.environ.get("PATH", "")

from fastapi import FastAPI, UploadFile, HTTPException, Depends, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel
from typing import List, Optional
import shutil
from pathlib import Path
from uuid import uuid4
from dotenv import load_dotenv
from models.model_utils import load_model, predict_audio
from models.local_models import (
    load_rf_model,
    predict_rf,
    load_keras_model,
    predict_keras,
)
import os

# Load environment variables
load_dotenv()

# Create uploads directory if it doesn't exist
UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)

app = FastAPI(title="Deepfake Audio Detector")

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static files
app.mount("/static", StaticFiles(directory="static"), name="static")

# Default paths (relative to project root)
DEFAULT_RF_MODEL = os.path.join(os.path.dirname(os.path.dirname(__file__)), "deepfake_audio_model_rf.pkl")
DEFAULT_KERAS_MODEL = os.path.join(os.path.dirname(os.path.dirname(__file__)), "deepfake_audio_model_norm.keras")

# Load model on startup
@app.on_event("startup")
async def startup_event():
    global model_dict, rf_model, keras_model, RF_MODEL_PATH, KERAS_MODEL_PATH
    
    # Load main model
    model_path = os.getenv("MODEL_PATH", "Gustking/wav2vec2-large-xlsr-deepfake-audio-classification")
    model_dict = load_model(model_path)
    print("Main model and feature extractor loaded successfully")
    
    # Set model paths from environment or use defaults
    RF_MODEL_PATH = os.getenv("RF_MODEL_PATH", DEFAULT_RF_MODEL)
    KERAS_MODEL_PATH = os.getenv("KERAS_MODEL_PATH", DEFAULT_KERAS_MODEL)
    
    print(f"RF model path: {RF_MODEL_PATH}")
    print(f"Keras model path: {KERAS_MODEL_PATH}")
    
    # Lazy-load local models on first use
    rf_model = None
    keras_model = None

class PredictionResult(BaseModel):
    label: str
    score: float
    is_real: bool
    confidence: float
    risk_rate: float

@app.get("/")
async def read_root():
    return FileResponse("static/index.html")

@app.post("/predict/", response_model=PredictionResult)
async def predict_audio_file(file: UploadFile, model: Optional[str] = Form(None)):
    if not file.filename.lower().endswith((".wav", ".mp3", ".ogg", ".flac")):
        raise HTTPException(status_code=400, detail="File must be an audio file (wav, mp3, ogg, flac)")
    
    # Use a unique filename to avoid collisions in parallel requests
    ext = Path(file.filename).suffix or ".wav"
    unique_name = f"{uuid4().hex}{ext}"
    file_path = UPLOAD_DIR / unique_name
    try:
        with file_path.open("wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        # Determine model selection
        selected = (model or "wav2vec2").strip().lower()

        if selected == "rf":
            # Lazy load RF model
            global rf_model
            try:
                if rf_model is None:
                    rf_model = load_rf_model(RF_MODEL_PATH)
                label, score = predict_rf(str(file_path), rf_model)
            except (ImportError, FileNotFoundError) as e:
                raise HTTPException(status_code=400, detail=f"RF model unavailable: {e}. Ensure scikit-learn is installed and model path is correct.")
            except Exception as e:
                raise HTTPException(status_code=500, detail=f"RF prediction failed: {e}")
        elif selected == "keras":
            global keras_model
            try:
                if keras_model is None:
                    keras_model = load_keras_model(KERAS_MODEL_PATH)
                label, score = predict_keras(str(file_path), keras_model)
            except ImportError as e:
                raise HTTPException(status_code=400, detail=f"Keras model unavailable: {e}. Install TensorFlow (tensorflow-macos on Apple Silicon).")
            except FileNotFoundError as e:
                raise HTTPException(status_code=400, detail=f"Keras model file not found: {e}")
            except Exception as e:
                raise HTTPException(status_code=500, detail=f"Keras prediction failed: {e}")
        else:
            # Default to wav2vec2 transformers pipeline
            result = predict_audio(str(file_path), model_dict)
            label = str(result[0]["label"]).upper()
            score = float(result[0]["score"])

        # Normalize label
        label_upper = label.upper()
        is_real = label_upper == "REAL"
        confidence = score * 100.0
        risk_rate = 100 - confidence if is_real else confidence
        
        return {
            "label": label_upper,
            "score": float(score),
            "is_real": is_real,
            "confidence": round(confidence, 2),
            "risk_rate": round(risk_rate, 2)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        # Clean up the uploaded file
        if file_path.exists():
            file_path.unlink()

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
