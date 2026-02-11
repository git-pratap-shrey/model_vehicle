# 🚗 Vehicle Detection (YOLOv8)

Real-time vehicle detection and counting using a custom-trained YOLOv8 model with OpenCV.

## Features
- Detects and classifies vehicles (cars, bikes, trucks, etc.)
- Live vehicle count overlay
- Two inference modes:
  - `inference.py` — sends detection data to a backend API
  - `inference3.py` — standalone with FPS and CPU/RAM monitoring

## Setup

```bash
pip install ultralytics opencv-python psutil requests
```

> **Note:** This repo uses **Git LFS** for the model weights. Make sure you have [Git LFS](https://git-lfs.com/) installed before cloning:
> ```bash
> git lfs install
> git clone https://github.com/git-pratap-shrey/model_vehicle.git
> ```

## Usage

```bash
# Run standalone detection (with performance stats)
python inference3.py car.mp4

# Run with backend API integration
python inference.py car.mp4

# Use webcam
python inference3.py 0

# Auto-detect .mp4 files in folder
python inference3.py
```

Press **`q`** to quit the detection window.

## Model

YOLOv8 model (`best.pt`, tracked via Git LFS) trained for vehicle detection.
