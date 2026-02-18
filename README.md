# Helmet Violation Detection System

A real-time AI-based system to detect helmet violations using YOLOv8 and OpenCV. This system identifies "Helmet" and "No-Helmet" (Violation) from a live webcam feed.

## Features

- **Real-time Detection**: Uses YOLOv8 for fast and accurate object detection.
- **Violation Logic**: Automatically flags "No-Helmet" detections as violations with visual alerts.
- **Visual Feedback**: Draws Red bounding boxes for Violations and Green for Compliant riders.
- **Modular Design**: Separate modules for training, inference, and logic for easy extension.

## Setup

### Prerequisites

- Python 3.8+
- CUDA-capable GPU (Recommended for high FPS)

### Installation

1.  Clone the repository:
    ```bash
    git clone https://github.com/Midhun-gg/Helmet_detection.git
    cd Helmet_detection
    ```
2.  Install dependencies:
    ```bash
    pip install -r requirements.txt
    ```

## Usage

### 1. Data Preparation

Structure your dataset in the `dataset/` directory as follows:

```
dataset/
 ├── images/
 │    ├── train/  # Training images
 │    └── val/    # Validation images
 ├── labels/
 │    ├── train/  # YOLO format labels for training
 │    └── val/    # YOLO format labels for validation
```

Ensure `data.yaml` points to these directories.

### 2. Training

To train the model on your dataset:

```bash
python train.py
```

Key hyperparameters in `train.py`:

- `epochs`: 50 (Adjust based on convergence)
- `imgsz`: 640
- `batch`: -1 (Auto-batching)

The best model will be saved to `models/helmet_detection/weights/best.pt`.

### 3. Inference

To run real-time detection on your webcam:

```bash
python detect.py
```

By default, this uses `yolov8n.pt`. **After training, update `detect.py` to use your best model:**

```python
# In detect.py
model = YOLO('models/helmet_detection/weights/best.pt')
```

## Project Structure

- `dataset/`: Training and validation data.
- `models/`: Trained models and checkpoints.
- `train.py`: Script to train YOLOv8 model.
- `detect.py`: Real-time inference script with webcam support.
- `utils.py`: Helper functions for violation logic and visualization.
- `data.yaml`: Dataset configuration file.
- `requirements.txt`: Python dependencies.

## Key Functions (utils.py)

- `violation_logic(class_id)`: Returns `True` if class is "No-Helmet".
- `draw_bounding_box(...)`: Draws styled boxes and text based on violation status.

## Future Improvements

- [ ] Number plate detection integration.
- [ ] Red-light violation detection.
- [ ] Cloud deployment support.
