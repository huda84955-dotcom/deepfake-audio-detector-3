import os
import pickle
from typing import Optional, Tuple

import numpy as np
import librosa

try:
    import tensorflow as tf  # type: ignore
except Exception:
    tf = None  # Will handle missing TF gracefully

# Legacy-compatible TF Keras shim
try:
    import tf_keras as tfk  # type: ignore
except Exception:
    tfk = None

# Standalone Keras 3 (for .keras format)
try:
    import keras as keras3  # type: ignore
except Exception:
    keras3 = None

from .model_utils import preprocess_audio
from .multi_model_utils import extract_mfcc_features


def load_rf_model(model_path: str):
    """
    Load a RandomForest (or sklearn) model from a .pkl file.
    Tries joblib.load() first, then falls back to pickle.load().
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"RF model not found at {model_path}")
    
    # Try joblib first (common for scikit-learn models, especially if compressed)
    try:
        import joblib
        model = joblib.load(model_path)
        print(f"Successfully loaded model using joblib from {model_path}")
        return model
    except Exception as e:
        print(f"Joblib load failed (will try pickle): {e}")
    
    # Fall back to pickle
    try:
        with open(model_path, 'rb') as f:
            model = pickle.load(f)
        print(f"Successfully loaded model using pickle from {model_path}")
        return model
    except Exception as e:
        raise ValueError(
            f"Failed to load model with both joblib and pickle. "
            f"File may be corrupted or in an unsupported format. Error: {e}"
        )


def _compute_mfcc_feature_vector(processed_path: str, want_dim: int = 13, target_sr: int = 16000) -> np.ndarray:
    """
    Compute a feature vector to match a target dimension using MFCC mean and optional deltas.
    - 13: MFCC mean only
    - 26: MFCC mean + delta mean
    - 39: MFCC mean + delta mean + delta-delta mean
    Returns shape (1, want_dim).
    """
    y, sr = librosa.load(processed_path, sr=target_sr, mono=True)
    n_mfcc = 13
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)  # (n_mfcc, T)
    mfcc_mean = np.mean(mfcc, axis=1)  # (13,)
    feats = [mfcc_mean]
    if want_dim >= 26:
        delta = librosa.feature.delta(mfcc)
        feats.append(np.mean(delta, axis=1))
    if want_dim >= 39:
        delta2 = librosa.feature.delta(mfcc, order=2)
        feats.append(np.mean(delta2, axis=1))
    vec = np.concatenate(feats, axis=0)
    # Adjust to exact size
    if vec.shape[0] < want_dim:
        vec = np.pad(vec, (0, want_dim - vec.shape[0]), mode='constant')
    elif vec.shape[0] > want_dim:
        vec = vec[:want_dim]
    return vec.reshape(1, -1)


def predict_rf(audio_path: str, rf_model) -> Tuple[str, float]:
    """
    Predict using the RandomForest model.
    - Extract MFCC features (13, mean over time) to match common training setup.
    - Returns (label, score) where score is the probability of the predicted label.
    """
    processed = preprocess_audio(audio_path)
    try:
        # Try to match model's expected feature dimension
        want_dim = 13
        try:
            n_features_in = getattr(rf_model, 'n_features_in_', None)
            if isinstance(n_features_in, int) and n_features_in in (13, 26, 39):
                want_dim = n_features_in
        except Exception:
            pass

        if want_dim in (13, 26, 39):
            feats = _compute_mfcc_feature_vector(processed, want_dim=want_dim)
        else:
            feats = extract_mfcc_features(processed)
        if feats is None:
            raise RuntimeError("Failed to extract MFCC features")

        # Try to get probabilities if available
        if hasattr(rf_model, "predict_proba"):
            proba = rf_model.predict_proba(feats)[0]
            # Map class index to label; try to detect class names
            classes = getattr(rf_model, "classes_", None)
            if classes is not None and len(classes) == 2:
                # Normalize classes to upper for comparison
                cls_upper = [str(c).upper() for c in classes]
                if "FAKE" in cls_upper and "REAL" in cls_upper:
                    fake_idx = cls_upper.index("FAKE")
                    real_idx = cls_upper.index("REAL")
                else:
                    # Fallback: assume index 1 is FAKE
                    fake_idx, real_idx = 1, 0
            else:
                # Fallback: assume index 1 is FAKE
                fake_idx, real_idx = 1, 0

            fake_p = float(proba[fake_idx])
            real_p = float(proba[real_idx])
            if fake_p >= real_p:
                return "FAKE", fake_p
            else:
                return "REAL", real_p
        else:
            # No predict_proba: use predict and assign score=1.0 for predicted label
            pred = rf_model.predict(feats)[0]
            label = str(pred).upper()
            if label not in {"FAKE", "REAL"}:
                # Map non-standard labels: 1->FAKE, 0->REAL by convention
                try:
                    label = "FAKE" if int(pred) == 1 else "REAL"
                except Exception:
                    label = "FAKE"  # default
            return label, 1.0
    finally:
        try:
            if processed and os.path.exists(processed):
                os.unlink(processed)
        except Exception:
            pass


def load_keras_model(model_path: str):
    """
    Load a Keras model saved as .keras (Keras 3 format) or legacy TF SavedModel/H5.
    Load order:
    1) tf-keras (best for legacy tf.keras-saved models with older configs)
    2) Keras 3 (for modern .keras format)
    3) tf.keras (fallback)
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Keras model not found at {model_path}")

    errors = []

    # Prefer tf-keras loader first for maximum backward compatibility
    if tfk is not None:
        try:
            model = tfk.models.load_model(model_path)
            print(f"Successfully loaded tf-keras model from {model_path}")
            return model
        except Exception as e:
            errors.append(f"tf-keras load failed: {e}")
            print(f"tf-keras load failed (will try keras3/tf.keras): {e}")

    # Try Keras 3 loader for .keras files
    if model_path.endswith('.keras') and keras3 is not None:
        try:
            model = keras3.models.load_model(model_path)
            print(f"Successfully loaded Keras v3 model from {model_path}")
            return model
        except Exception as e:
            errors.append(f"Keras3 load failed: {e}")
            print(f"Keras3 load failed (will try tf.keras): {e}")

    # Fallback to tf.keras loader (handles TF SavedModel/H5, and sometimes .keras if compatible)
    if tf is not None:
        try:
            model = tf.keras.models.load_model(model_path)
            print(f"Successfully loaded TF Keras model from {model_path}")
            return model
        except Exception as e:
            errors.append(f"tf.keras load failed: {e}")

    if keras3 is None and tf is None:
        raise ImportError("Neither Keras 3 nor TensorFlow is available. Please install 'keras' or 'tensorflow'.")

    raise ValueError(
        "Failed to load Keras model. "
        + " | ".join(errors) if errors else "Unknown Keras loading error."
    )


def _prepare_waveform(processed_wav_path: str, target_len: int = 32000, target_sr: int = 16000) -> np.ndarray:
    """
    Load processed WAV and return a mono waveform of target_len samples at target_sr.
    Pads with zeros if shorter; center-crops if longer.
    """
    y, sr = librosa.load(processed_wav_path, sr=target_sr, mono=True)
    if y.shape[0] < target_len:
        pad = target_len - y.shape[0]
        y = np.pad(y, (0, pad), mode='constant')
    elif y.shape[0] > target_len:
        # center crop 2s
        start = (y.shape[0] - target_len) // 2
        y = y[start:start + target_len]
    return y.astype(np.float32)


def predict_keras(audio_path: str, keras_model) -> Tuple[str, float]:
    """
    Predict using the Keras model.
    Heuristics:
    - If input rank is 3 (batch, time, channels): feed raw waveform matching expected time length as (1, T, 1).
    - If input rank is 2 (batch, features): feed MFCC-based vector sized to expected features (13/26/39).
    - Output handling:
      * If output shape is (1,1): sigmoid -> FAKE prob.
      * If output shape is (1,2): softmax -> take argmax; score is max prob.
    """
    processed = preprocess_audio(audio_path)
    try:
        input_shape = keras_model.input_shape  # e.g., (None, 32000, 1) or (None, 13)
        rank = len(input_shape)

        if rank == 3:
            # Raw waveform path
            T = input_shape[1] if isinstance(input_shape[1], int) and input_shape[1] is not None else 32000
            y = _prepare_waveform(processed, target_len=T, target_sr=16000)
            x = y.reshape(1, T, 1)
        elif rank == 2:
            # Feature vector path
            want_dim = input_shape[1] if isinstance(input_shape[1], int) and input_shape[1] is not None else 13
            if want_dim in (13, 26, 39):
                feats = _compute_mfcc_feature_vector(processed, want_dim=want_dim)
            else:
                feats = extract_mfcc_features(processed)
            if feats is None:
                raise RuntimeError("Failed to extract MFCC features for Keras model input")
            x = feats
        else:
            raise ValueError(f"Unsupported Keras model input rank: {rank}, shape: {input_shape}")

        pred = keras_model.predict(x, verbose=0)
        pred = np.array(pred)

        if pred.ndim == 2 and pred.shape[1] == 1:
            fake_p = float(pred[0, 0])
            label = "FAKE" if fake_p >= 0.5 else "REAL"
            score = fake_p if label == "FAKE" else 1.0 - fake_p
            return label, score
        elif pred.ndim == 2 and pred.shape[1] == 2:
            probs = pred[0]
            idx = int(np.argmax(probs))
            score = float(probs[idx])
            label = "FAKE" if idx == 1 else "REAL"
            return label, score
        else:
            # Fallback: treat >0.5 as FAKE on first logit
            val = float(pred.flatten()[0])
            label = "FAKE" if val >= 0.5 else "REAL"
            score = val if label == "FAKE" else 1.0 - val
            return label, score
    finally:
        try:
            if processed and os.path.exists(processed):
                os.unlink(processed)
        except Exception:
            pass
