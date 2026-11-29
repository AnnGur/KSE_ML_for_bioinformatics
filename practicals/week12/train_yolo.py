"""Train a YOLO model on the week 12 colony dataset (generalisation of train_yolo11n_224.py).

Same protocol: COCO-pretrained weights, 100 epochs, batch 16, patience 30, seed 221026, validation max_det 600.
Usage: python train_yolo.py <dataset YAML> <run name> <weights, e.g. yolo11s.pt> <image size> [batch size, default 16]
"""
import sys
from pathlib import Path

from ultralytics import YOLO, settings

settings.update({"mlflow": False})
WEEK12 = Path(__file__).resolve().parent
data_yaml, run_name, weights, size = Path(sys.argv[1]).resolve(), sys.argv[2], sys.argv[3], int(sys.argv[4])
batch = int(sys.argv[5]) if len(sys.argv) > 5 else 16
YOLO(weights).train(data=str(data_yaml), imgsz=size, epochs=100, batch=batch, patience=30, seed=221026, max_det=600, device="mps",
                    workers=0, project=str(WEEK12 / "runs"), name=run_name, exist_ok=True, plots=False)
