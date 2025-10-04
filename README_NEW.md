# Deepfake Audio Detector

A web application that detects deepfake audio using multiple machine learning models, including Wav2Vec2 and MFCC + Random Forest, served via FastAPI.

## Features

- Upload audio files (WAV, MP3, OGG, FLAC)
- Simultaneous analysis using multiple detection models
- Real-time analysis of audio authenticity
- Confidence score and risk assessment for each model
- Combined overall decision based on all models
- Modern, responsive UI with detailed results visualization
- Easy to deploy and extend

## Prerequisites

- Python 3.10.18
- pip (Python package manager)
- FFmpeg (for audio processing)
- Git (optional)

## Installation

1. **Clone the repository** (or download and extract the ZIP file):
   ```bash
   git clone https://github.com/yourusername/deepfake-audio-detector.git
   cd deepfake-audio-detector
   ```
   
   Or update your existing repository:
   ```bash
   git pull origin main  # or your branch name
   ```

2. **Create and activate a conda environment**:
   ```bash
   # Create a new conda environment with Python 3.10
   conda create -n deepfake-audio3 python=3.10.18
   
   # Activate the environment
   conda activate deepfake-audio3
   ```

3. **Install FFmpeg**:
   - On macOS (using Homebrew):
     ```bash
     brew install ffmpeg
     ```
   - On Ubuntu/Debian:
     ```bash
     sudo apt-get update
     sudo apt-get install ffmpeg
     ```
   - On Windows:
     - Download from [FFmpeg's official website](https://ffmpeg.org/download.html)
     - Add FFmpeg's bin directory to your system's PATH

4. **Install Python dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## Running the Application

### Single Model Version
```bash
# Run the original single-model version
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

### Multi-Model Version
```bash
# Make the script executable (only needed once)
chmod +x run_multi_model.sh

# Run the multi-model version
./run_multi_model.sh
```

Then open your browser to [http://localhost:8000](http://localhost:8000)

## Project Structure

```
deepfake-audio-detector/
├── app/
│   ├── __init__.py
│   ├── main.py                 # Original single-model FastAPI app
│   ├── app_multi_fixed.py      # Multi-model FastAPI app
│   ├── static/                 # Frontend assets
│   │   ├── index.html          # Original single-model UI
│   │   └── multi_index.html    # Multi-model UI
│   └── models/
│       ├── __init__.py
│       ├── model_utils.py      # Original model utilities
│       └── multi_model_utils.py # Multi-model utilities
├── uploads/                    # Temporary storage for uploaded files
├── requirements.txt            # Python dependencies
├── run_multi_model.sh          # Script to run the multi-model version
└── README.md                   # This file
```

## How It Works

1. **Audio Upload**: Users can upload an audio file through the web interface.
2. **Audio Preprocessing**: The audio is converted to 16kHz mono WAV format for consistent processing.
3. **Model Inference**: The audio is analyzed by multiple detection models in parallel.
4. **Result Aggregation**: Results from all models are combined to provide an overall assessment.
5. **Visualization**: Results are displayed in an intuitive, interactive interface.

## Supported Models

1. **Wav2Vec2 Model**
   - Transformer-based model fine-tuned for deepfake audio detection
   - Analyzes raw audio waveforms to detect subtle artifacts

2. **MFCC + Random Forest**
   - Traditional machine learning approach using Mel-frequency cepstral coefficients
   - Provides an alternative detection method to complement the neural network

## Customization

### Adding New Models

To add a new model:

1. Add your model loading and prediction code to `app/models/multi_model_utils.py`
2. Update the `load_models()` function to include your model
3. Add a new prediction handler in the `predict_audio()` function
4. Update the frontend in `app/static/multi_index.html` to display the new model's results

### Environment Variables

Create a `.env` file in the project root with any required environment variables:

```
# Example .env file
MODEL_CACHE_DIR=./model_cache
LOG_LEVEL=INFO
```

## Troubleshooting

- **FFmpeg not found**: Ensure FFmpeg is installed and in your system PATH
- **CUDA out of memory**: Try running on CPU or reduce batch size
- **Model download issues**: Check your internet connection or manually download the models

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- [Hugging Face Transformers](https://huggingface.co/transformers/)
- [FastAPI](https://fastapi.tiangolo.com/)
- [Tailwind CSS](https://tailwindcss.com/)

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.
