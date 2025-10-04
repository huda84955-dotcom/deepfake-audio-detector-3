#!/bin/bash

# Create uploads directory if it doesn't exist
mkdir -p uploads

# Install dependencies if needed
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
    source venv/bin/activate
    pip install --upgrade pip
    pip install -r requirements.txt
else
    source venv/bin/activate
fi

# Set environment variables
export $(grep -v '^#' .env | xargs)

# Run the application
echo "Starting Deepfake Audio Detector..."
echo "Access the application at: http://localhost:$PORT"
cd app && uvicorn main:app --reload --host $HOST --port $PORT
