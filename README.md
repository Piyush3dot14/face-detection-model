# Face Detection Model

## Features
- VGG16-based TensorFlow face detector
- IoU loss (final IoU ≈ 0.692)
- Albumentations + LabelMe pipeline
- OpenCV real-time inference
- Non-Max Suppression for clean bounding boxes

## Run
```bash
pip install -r requirements.txt
python training/train.py
python inference/realtime.py
