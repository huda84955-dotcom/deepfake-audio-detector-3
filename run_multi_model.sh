#!/bin/bash

# Set the project root directory
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Activate conda environment
source $(conda info --base)/etc/profile.d/conda.sh
conda activate deepfake-audio3

# Set Python path to include the project root
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH}"

# Create uploads directory if it doesn't exist
mkdir -p "${PROJECT_ROOT}/uploads"

# Run the multi-model FastAPI application
cd "${PROJECT_ROOT}/app"
python -m uvicorn app_multi_new:app --host 0.0.0.0 --port 8000 --reload
