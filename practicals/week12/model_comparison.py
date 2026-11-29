"""Compare trained checkpoints (model size, input size) with Ultralytics' validation on the clean validation set.

Usage: python model_comparison.py <dataset yaml> <output json> <label=checkpoint@imgsz> [...]
"""
import json
import sys
import tempfile
from pathlib import Path

from ultralytics import YOLO, settings

settings.update({"mlflow": False})
data_yaml, out_json = sys.argv[1], sys.argv[2]
rows = []
for spec in sys.argv[3:]:
    label, rest = spec.split("=", 1)
    checkpoint, size = rest.rsplit("@", 1)
    model = YOLO(checkpoint)
    r = model.val(data=data_yaml, imgsz=int(size), max_det=600, iou=0.7, conf=0.001, device="cpu", plots=False, verbose=False,
                  project=tempfile.gettempdir() + "/model_comparison_runs", name="v", exist_ok=True)
    parameters = sum(p.numel() for p in model.model.parameters())
    rows.append({"model": label, "input size": int(size), "parameters (M)": parameters / 1e6, "mAP50": float(r.box.map50),
                 "mAP50-95": float(r.box.map), "precision": float(r.box.mp), "recall": float(r.box.mr)})
    print(rows[-1], flush=True)
json.dump(rows, open(out_json, "w"), indent=1)
