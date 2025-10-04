# Deepfake Audio Detector

A web application that detects deepfake audio using the Hugging Face Transformers library and FastAPI.

## Features

- Upload audio files (WAV, MP3, OGG, FLAC)
- Real-time analysis of audio authenticity
- Confidence score and risk assessment
- Modern, responsive UI
- Easy to deploy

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

2. **Create and activate a conda environment**:
   ```bash
   # Create a new conda environment with Python 3.8+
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
   # Install PyTorch with CUDA support (recommended for GPU acceleration)
   conda install pytorch torchvision torchaudio pytorch-cuda=12.1 -c pytorch -c nvidia
   
   # Install remaining requirements
   pip install -r requirements.txt
   ```

5. **Verify FFmpeg installation**:
   ```bash
   ffmpeg -version
   ```

## Configuration

1. **Set up environment variables**:
   ```bash
   # On macOS/Linux
   echo 'export PATH="/opt/homebrew/bin:$PATH"' >> ~/.zshrc  # or ~/.bashrc
   source ~/.zshrc  # or ~/.bashrc
   
   # Copy the example environment file
   cp .env.example .env
   ```

2. Edit the `.env` file to configure your settings:
   ```
   MODEL_PATH=Gustking/wav2vec2-large-xlsr-deepfake-audio-classification
   HOST=0.0.0.0
   ```

## Running the Application

1. **Start the server**:
   ```bash
   # Make sure you're in the project directory
   cd deepfake-audio-detector
   
   # Activate the conda environment if not already activated
   conda activate deepfake-audio
   
   # Start the server
   cd app
   uvicorn main:app --reload
   ```

2. **Access the application**:
   Open your web browser and navigate to `http://localhost:8000`

## Using the Application

1. Click the upload area or drag and drop an audio file
2. Wait for the analysis to complete
3. View the results including:
   - Prediction (Real/Fake)
   - Confidence level
   - Risk assessment

## API Endpoints

The application provides the following API endpoints:

- `POST /predict/` - Upload an audio file for analysis
- `GET /` - Main web interface

## Development

### Project Structure

```
.
├── app/
│   ├── __init__.py
│   ├── main.py              # FastAPI application
│   ├── models/
│   │   └── model_utils.py   # Model loading and prediction
│   └── static/
│       ├── css/
│       │   └── style.css    # Custom styles
│       └── js/
│           └── main.js      # Frontend JavaScript
├── tests/                   # Test files
├── .env                    # Environment variables
├── .gitignore
├── README.md
└── requirements.txt        # Python dependencies
```

