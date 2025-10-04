"""
Multi-model utilities for deepfake audio detection.
This module supports multiple models with a consistent interface.
"""
import os
import torch
import librosa
import numpy as np
from typing import Dict, Any, Optional
from transformers import pipeline, AutoFeatureExtractor
import tempfile
from pathlib import Path

# Import the existing preprocessing function
from .model_utils import preprocess_audio

def load_models() -> Dict[str, Dict[str, Any]]:
    """
    Load all audio classification models and their feature extractors.
    Returns a dictionary of model dictionaries.
    """
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Using device: {device}")
    
    models = {}
    
    try:
        # Load wav2vec2 model
        print("Loading wav2vec2 model...")
        # Let transformers auto-select device (consistent with notebook)
        wav2vec2_model = pipeline(
            "audio-classification",
            model="Gustking/wav2vec2-large-xlsr-deepfake-audio-classification"
        )
        wav2vec2_feature_extractor = AutoFeatureExtractor.from_pretrained(
            "Gustking/wav2vec2-large-xlsr-deepfake-audio-classification"
        )
        
        models['wav2vec2'] = {
            'model': wav2vec2_model,
            'feature_extractor': wav2vec2_feature_extractor,
            'device': device,
            'name': 'Wav2Vec2 Model',
            'description': 'Transformer-based model fine-tuned for deepfake audio detection',
            'model_type': 'wav2vec2'
        }
    except Exception as e:
        print(f"Error loading wav2vec2 model: {e}")
    
    try:
        # Load MFCC + Random Forest model
        print("Loading MFCC + Random Forest model...")
        # This is a placeholder - in a real implementation, you would load your pre-trained model here
        mfcc_rf_model = {
            'predict': lambda x: [{'label': 'FAKE', 'score': 0.75}],  # Example prediction
            'model_type': 'mfcc_rf'
        }
        
        models['mfcc_rf'] = {
            'model': mfcc_rf_model,
            'feature_extractor': None,  # MFCC features are extracted separately
            'device': device,
            'name': 'MFCC + Random Forest',
            'description': 'Random Forest classifier using MFCC features',
            'model_type': 'mfcc_rf'
        }
    except Exception as e:
        print(f"Error loading MFCC + Random Forest model: {e}")
    
    return models

def extract_mfcc_features(audio_path: str, n_mfcc: int = 13) -> Optional[np.ndarray]:
    """
    Extract MFCC features from audio file.
    
    Args:
        audio_path: Path to the audio file
        n_mfcc: Number of MFCC coefficients to extract
        
    Returns:
        MFCC features as a numpy array, or None if extraction fails
    """
    try:
        # Load audio file
        y, sr = librosa.load(audio_path, sr=16000, mono=True)
        
        # Extract MFCC features
        mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
        
        # Take the mean across time
        mfccs_mean = np.mean(mfccs.T, axis=0)
        
        return mfccs_mean.reshape(1, -1)  # Reshape for model prediction
    except Exception as e:
        print(f"Error extracting MFCC features: {e}")
        return None

def predict_audio(audio_path: str, model_dict: Dict[str, Any]) -> Dict[str, Any]:
    """
    Make prediction on an audio file using the specified model.
    
    Args:
        audio_path: Path to the audio file
        model_dict: Dictionary containing model and metadata
        
    Returns:
        Dictionary containing prediction results
    """
    processed_path = None
    try:
        # Preprocess the audio to 16kHz mono WAV
        processed_path = preprocess_audio(audio_path)
        
        model_type = model_dict.get('model_type', 'wav2vec2')
        
        if model_type == 'wav2vec2':
            # Call the pipeline directly on the file path (consistent with notebook)
            result = model_dict['model'](processed_path)
            
            if isinstance(result, list) and len(result) > 0:
                # Get the first prediction (highest score)
                prediction = result[0]
                return {
                    'label': prediction['label'],
                    'score': float(prediction['score']),
                    'model_type': 'wav2vec2',
                    'model_name': model_dict.get('name', 'Wav2Vec2 Model'),
                    'success': True
                }
            
        elif model_type == 'mfcc_rf':
            # Extract MFCC features
            features = extract_mfcc_features(processed_path)
            
            if features is not None:
                # Make prediction using MFCC + Random Forest model
                # This is a placeholder - in a real implementation, you would call your model here
                prediction = model_dict['model']['predict'](features)
                
                if isinstance(prediction, list) and len(prediction) > 0:
                    result = prediction[0]
                    return {
                        'label': result['label'],
                        'score': float(result['score']),
                        'model_type': 'mfcc_rf',
                        'model_name': model_dict.get('name', 'MFCC + Random Forest'),
                        'success': True
                    }
        
        # If we get here, something went wrong
        return {
            'label': 'UNKNOWN',
            'score': 0.0,
            'error': 'Prediction failed',
            'model_type': model_type,
            'model_name': model_dict.get('name', 'Unknown Model'),
            'success': False
        }
            
    except Exception as e:
        return {
            'label': 'ERROR',
            'score': 0.0,
            'error': str(e),
            'model_type': model_dict.get('model_type', 'unknown'),
            'model_name': model_dict.get('name', 'Unknown Model'),
            'success': False
        }
    finally:
        # Clean up temporary file
        if processed_path and os.path.exists(processed_path):
            try:
                os.unlink(processed_path)
            except:
                pass

def predict_all_models(audio_path: str, models: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """
    Run prediction on an audio file using all available models.
    
    Args:
        audio_path: Path to the audio file
        models: Dictionary of loaded models from load_models()
        
    Returns:
        Dictionary mapping model names to their prediction results
    """
    results = {}
    
    for model_name, model_dict in models.items():
        print(f"Running prediction with {model_name}...")
        results[model_name] = predict_audio(audio_path, model_dict)
    
    return results
