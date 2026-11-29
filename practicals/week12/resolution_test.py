"""Run the model trained at 224 px on the validation images at larger input sizes, without retraining.

Also checks two inference settings (detection cap, NMS IoU threshold) at 224 px.
Usage: python resolution_test.py <checkpoint.pt> <dataset yaml> <output json>
"""
import json
import sys
import tempfile

from ultralytics import YOLO, settings

settings.update({"mlflow": False})
model = YOLO(sys.argv[1])
configs = [("224 px (as trained), max_det 600, NMS IoU 0.7", 224, 600, 0.7), ("224 px, max_det 1500", 224, 1500, 0.7),
           ("224 px, NMS IoU 0.8", 224, 600, 0.8), ("320 px", 320, 1500, 0.7), ("416 px", 416, 1500, 0.7), ("640 px", 640, 1500, 0.7)]
rows = []
for name, size, max_det, iou in configs:
    r = model.val(data=sys.argv[2], imgsz=size, max_det=max_det, iou=iou, conf=0.001, device="cpu", plots=False, verbose=False,
                  project=tempfile.gettempdir() + "/resolution_test_runs", name="v", exist_ok=True)
    rows.append({"setting": name, "mAP50": float(r.box.map50), "mAP50-95": float(r.box.map), "precision": float(r.box.mp), "recall": float(r.box.mr)})
    print(rows[-1], flush=True)
json.dump(rows, open(sys.argv[3], "w"), indent=1)
