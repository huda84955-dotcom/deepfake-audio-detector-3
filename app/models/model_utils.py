import os
import torch
import librosa
import soundfile as sf
import numpy as np
from transformers import pipeline, AutoFeatureExtractor
import tempfile
import ffmpeg
from pathlib import Path

def load_model(model_path: str):
    """
    Load the audio classification model and feature extractor
    """
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Using device: {device}")
    
    # Load model and feature extractor
    # Let transformers auto-select the device (matches notebook behavior)
    model = pipeline(
        "audio-classification",
        model=model_path
    )
    
    # Also load the feature extractor separately for more control
    feature_extractor = AutoFeatureExtractor.from_pretrained(model_path)
    
    return {
        'model': model,
        'feature_extractor': feature_extractor,
        'device': device
    }

def preprocess_audio(audio_path: str, target_sr: int = 16000):
    """
    Preprocess audio file to ensure 16kHz mono WAV format
    Returns path to processed audio file
    """
    try:
        # Create a temporary file for the processed audio
        with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp_file:
            output_path = tmp_file.name
        
        # Use ffmpeg to convert and resample the audio
        (
            ffmpeg
            .input(audio_path)
            .output(
                output_path,
                ar=target_sr,  # target sample rate
                ac=1,          # mono channel
                acodec='pcm_s16le',  # 16-bit WAV
                loglevel='error'
            )
            .overwrite_output()
            .run(capture_stdout=True, capture_stderr=True)
        )
        
        return output_path
    except Exception as e:
        if os.path.exists(output_path):
            os.unlink(output_path)
        raise Exception(f"Audio preprocessing failed: {str(e)}")

def _aggregate_wav2vec2(outputs):
    """Aggregate a list of pipeline outputs (each is list of {label, score}) into a single two-label list.
    Assumes labels 'fake' and 'real'. Returns like pipeline: sorted by descending score.
    """
    if not outputs:
        return [{'label': 'real', 'score': 0.5}, {'label': 'fake', 'score': 0.5}]
    sums = {'real': 0.0, 'fake': 0.0}
    n = 0
    for out in outputs:
        if isinstance(out, list):
            # Expect two entries
            for e in out:
                lbl = str(e.get('label', '')).lower()
                sc = float(e.get('score', 0.0))
                if lbl in sums:
                    sums[lbl] += sc
            n += 1
    if n == 0:
        return [{'label': 'real', 'score': 0.5}, {'label': 'fake', 'score': 0.5}]
    avg = {k: v / n for k, v in sums.items()}
    items = [{'label': k, 'score': float(v)} for k, v in avg.items()]
    items.sort(key=lambda x: x['score'], reverse=True)
    return items

def predict_audio(audio_path: str, model_dict):
    """
    Make prediction on an audio file with proper preprocessing
    """
    processed_path = None
    try:
        # Preprocess the audio to 16kHz mono WAV
        processed_path = preprocess_audio(audio_path)
        # Determine duration
        try:
            y, sr = librosa.load(processed_path, sr=16000, mono=True)
            duration = y.shape[0] / sr if sr else 0
        except Exception:
            y, sr, duration = None, None, 0

        # If short clip (~<=2.5s), call pipeline on file path (matches notebook)
        if duration and duration <= 2.5:
            return model_dict['model'](processed_path)

        # Otherwise, run sliding window (2s) aggregation for robust long-audio inference
        if y is None or sr is None:
            # Fallback to single pass
            return model_dict['model'](processed_path)

        win = 32000  # 2 seconds at 16kHz
        hop = 32000  # non-overlapping; can change to 16000 for 50% overlap
        outputs = []
        for start in range(0, max(1, len(y) - win + 1), hop):
            chunk = y[start:start + win]
            if chunk.shape[0] < win:
                # pad last chunk
                pad = win - chunk.shape[0]
                chunk = np.pad(chunk, (0, pad), mode='constant')
            out = model_dict['model']({'array': chunk, 'sampling_rate': 16000})
            outputs.append(out)

        return _aggregate_wav2vec2(outputs)
    except Exception as e:
        raise Exception(f"Error during prediction: {str(e)}")
    finally:
        # Clean up temporary file
        if processed_path and os.path.exists(processed_path):
            os.unlink(processed_path)
