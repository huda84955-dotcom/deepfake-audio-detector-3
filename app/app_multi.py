"""
Multi-model FastAPI application for deepfake audio detection.
"""
import os
import sys
from pathlib import Path
from fastapi import FastAPI, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel
from typing import List, Optional, Dict, Any
import shutil
from dotenv import load_dotenv

# Add parent directory to path to allow importing from models
sys.path.append(str(Path(__file__).parent.parent))

# Import our multi-model utilities
from models.multi_model_utils import load_models, predict_all_models

# Load environment variables
load_dotenv()

# Create uploads directory if it doesn't exist
UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)

app = FastAPI(title="Deepfake Audio Detector - Multi-Model")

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

# Load models on startup
models = {}

@app.on_event("startup")
async def startup_event():
    """Load all models when the application starts"""
    global models
    models = load_models()
    if not models:
        raise RuntimeError("Failed to load any models")
    print(f"Loaded {len(models)} models: {', '.join(models.keys())}")

class PredictionResult(BaseModel):
    """Response model for prediction results"""
    model_name: str
    model_type: str
    label: str
    score: float
    success: bool
    error: Optional[str] = None

class PredictionResponse(BaseModel):
    """Response model for the prediction endpoint"""
    predictions: Dict[str, PredictionResult]
    overall_decision: str
    overall_confidence: float

@app.get("/")
async def read_root():
    """Root endpoint that serves the main page"""
    return FileResponse("static/multi_index.html")

@app.post("/api/predict", response_model=PredictionResponse)
async def predict_audio_file(file: UploadFile):
    """Handle audio file upload and run predictions using all available models."""
    # Check if file was uploaded
    if not file:
        raise HTTPException(status_code=400, detail="No file provided")
    
    # Check file type
    file_ext = Path(file.filename).suffix.lower()
    if file_ext not in ['.wav', '.mp3', '.ogg', '.flac']:
        raise HTTPException(status_code=400, detail="Unsupported file type")
    
    # Save the uploaded file
    file_path = UPLOAD_DIR / file.filename
    try:
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        # Run predictions using all models
        results = predict_all_models(str(file_path), models)
        
        # Process results
        prediction_results = {}
        overall_scores = []
        
        for model_name, result in results.items():
            if result.get('success', False):
                # Convert score to 0-1 range if needed
                score = result['score']
                if score > 1.0:  # If score is in percentage
                    score = score / 100.0
                overall_scores.append(score)
            
            # Add to prediction results
            prediction_results[model_name] = PredictionResult(
                model_name=result.get('model_name', model_name),
                model_type=result.get('model_type', 'unknown'),
                label=result.get('label', 'ERROR'),
                score=result.get('score', 0.0),
                success=result.get('success', False),
                error=result.get('error')
            )
        
        # Calculate overall decision (simple majority vote)
        overall_decision = "REAL"
        overall_confidence = 0.0
        
        if overall_scores:
            avg_score = sum(overall_scores) / len(overall_scores)
            overall_confidence = avg_score * 100  # Convert to percentage
            overall_decision = "FAKE" if avg_score > 0.5 else "REAL"
        
        return {
            "predictions": prediction_results,
            "overall_decision": overall_decision,
            "overall_confidence": overall_confidence
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        # Clean up the uploaded file
        try:
            if file_path.exists():
                file_path.unlink()
        except:
            pass

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
