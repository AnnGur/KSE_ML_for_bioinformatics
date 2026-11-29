"""Export the retrained YOLO11n to TFLite (FP32/FP16 and calibrated INT8) with Ultralytics' SavedModel route.

The course exporter (week7/export_yolo11n_esp32.py) is not in the repository, so this is NOT the board exporter:
no split outputs and no ESP32 clipping fix. INT8 calibration uses the training images only.

Usage: python export_tflite.py <checkpoint.pt> <colonies.yaml> <output dir>   (environment variable IMGSZ: input size, default 224)
"""
import os
import shutil
import sys
from pathlib import Path

from ultralytics import YOLO, settings

settings.update({"mlflow": False})
checkpoint, data_yaml, out_dir = (Path(a).resolve() for a in sys.argv[1:4])
out_dir.mkdir(parents=True, exist_ok=True)
model_path = out_dir / "student_model.pt"
shutil.copy(checkpoint, model_path)

YOLO(model_path).export(format="saved_model", imgsz=int(os.environ.get("IMGSZ", 224)), quantize=8, data=str(data_yaml), split="train",
                        fraction=1.0, device="cpu")
