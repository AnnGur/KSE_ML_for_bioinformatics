"""Retrain YOLO11n on the Practical 7 colony data at the board input size (224 px).

Same protocol as the week 7 nano models except the image size: COCO-pretrained yolo11n.pt, 100 epochs, batch 16,
early-stopping patience 30, seed 221026, validation max_det 600 (up to 594 colonies per validation image).
Data: see build_dataset.py (provided labelled images + my 28 CVAT images for training, 48 labelled Practical 7 images for validation).

Usage: python train_yolo11n_224.py <path to the dataset YAML> <run name>
"""
import sys
from pathlib import Path

from ultralytics import YOLO, settings

settings.update({"mlflow": False})          # keep tracking files out of the repository
WEEK12 = Path(__file__).resolve().parent
data_yaml, run_name = Path(sys.argv[1]).resolve(), sys.argv[2]

model = YOLO("yolo11n.pt")
model.train(data=str(data_yaml), imgsz=224, epochs=100, batch=16, patience=30, seed=221026, max_det=600,
            device="mps", workers=0, project=str(WEEK12 / "runs"), name=run_name, exist_ok=True, plots=False)
