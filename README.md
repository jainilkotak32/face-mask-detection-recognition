# Face Mask Detection and Recognition System

A real-time face mask detection and face recognition system built with Python, OpenCV, and Streamlit. This application combines deep learning models to detect whether people are wearing face masks and recognize known individuals.

## Features

- **Live Face Recognition**: Real-time webcam feed with face detection and recognition using face encodings
- **Image Face Recognition**: Upload images for face detection and recognition
- **Live Mask Detection**: Real-time webcam feed for mask detection with confidence scores
- **Image Mask Detection**: Upload images to detect face masks
- **Manage Known Faces**: Add, view, and delete known faces for the recognition system
- **Multi-face Detection**: Detect and recognize multiple faces in a single frame
- **Confidence Scoring**: Displays confidence percentages for mask detection
- **Color-coded Results**: Green for masked/recognized, red for unmasked/unknown

## Requirements

- Python 3.12.8+
- Webcam (for live features)
- 2GB+ RAM recommended

## Installation

### 1. Clone the Repository
```bash
git clone <repository-url>
cd face-mask-detection-recognition
```

### 2. Create a Virtual Environment
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Verify Model Files
Ensure the following model files are in the `models/` directory:
- `models/face_detection/deploy.prototxt` - Face detection architecture
- `models/face_detection/res10_300x300_ssd_iter_140000.caffemodel` - Face detection weights
- `models/mask_detection/mobilenetv2_fold05_best.h5` - Mask detection model

## Running the Application

### Start the Streamlit App
```bash
streamlit run frontend/app.py
```

The application will open in your default web browser at `http://localhost:8501`

### Navigating the App

1. **Home** - Overview of the application and its features
2. **Live Face Recognition** - Real-time recognition from webcam with mask detection overlay
3. **Image Face Recognition** - Upload an image to detect and recognize faces
4. **Live Mask Detection** - Real-time mask detection from webcam
5. **Image Mask Detection** - Upload an image to detect face masks
6. **Manage Known Faces**:
   - **Add New Face** - Register a new person by uploading their face image
   - **View Known Faces** - See all registered faces
   - **Delete Face** - Remove a person from the system

## Project Structure

```
face-mask-detection-recognition/
├── README.md
├── requirements.txt
├── models/
│   ├── face_detection/
│   │   ├── deploy.prototxt
│   │   └── res10_300x300_ssd_iter_140000.caffemodel
│   └── mask_detection/
│       └── mobilenetv2_fold05_best.h5
├── backend/
│   ├── __init__.py
│   ├── face_extractor.py       # Face extraction logic
│   ├── face_manager.py         # Face encoding management
│   ├── face_recognizer.py      # Recognition logic
│   ├── __pycache__/
│   └── data/
│       └── metadata.json       # Known faces storage
└── frontend/
    ├── __init__.py
    └── app.py                  # Streamlit UI
```