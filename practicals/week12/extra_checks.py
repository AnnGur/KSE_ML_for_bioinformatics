"""Three checks of explanations used in the report. Output: extra_checks.json

A. Does rectangular batching explain why my evaluator gives mAP50 0.278 while Ultralytics' validation gives about 0.285?
B. Why does the clipped INT8 model output zero-width boxes? (raw box outputs of its float32 and INT8 versions)
C. Are labels missing on the validation images? (share of confident predictions that overlap no labelled box at all)

Usage: python extra_checks.py <checkpoint.pt> <dataset yaml> <validation images dir> <validation labels dir> <artifact dir> <output json>
"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
try:
    from ai_edge_litert.interpreter import Interpreter
except ImportError:                                  # fall back to TensorFlow's (deprecated) interpreter
    from tensorflow.lite.python.interpreter import Interpreter
from PIL import Image
from torchvision.ops import box_iou, nms
from ultralytics import YOLO, settings
from ultralytics.data.augment import LetterBox

settings.update({"mlflow": False})
checkpoint, data_yaml, images_dir, labels_dir, artifacts, out_json = (Path(a) for a in sys.argv[1:7])
SIZE = 224
letterbox = LetterBox((SIZE, SIZE), auto=False)
torch.set_num_threads(2)
model = YOLO(str(checkpoint))
images = sorted(images_dir.iterdir())
result = {}

# A. rectangular batches against square letterboxing in Ultralytics' own validation
tmp = tempfile.mkdtemp()
result["A_rect_batching"] = {}
for rect in (True, False):
    r = model.val(data=str(data_yaml), imgsz=SIZE, rect=rect, batch=16, max_det=600, iou=0.7, conf=0.001, device="cpu", plots=False,
                  verbose=False, project=tmp, name="v", exist_ok=True)
    result["A_rect_batching"][f"rect={rect}"] = {"mAP50": float(r.box.map50), "mAP50-95": float(r.box.map)}

# B. raw box widths / heights of the three most confident anchors in one validation image: PyTorch, clipped float32, clipped INT8
net = model.model.eval()
x = np.asarray(Image.open(images[0]).convert("RGB").resize((SIZE, SIZE)), dtype=np.float32)[None] / 255.0
with torch.no_grad():
    ref = net(torch.from_numpy(x).permute(0, 3, 1, 2))[0].numpy()[0]
top = np.argsort(-ref[4])[:3]
result["B_clipped_graph"] = {"image": images[0].name, "PyTorch w,h": ref[2:4, top].T.round(1).tolist()}
for name in ("float32", "full_integer_quant"):
    it = Interpreter(model_path=str(artifacts / "split_clip_saved_model" / f"student_model_split_clip_{name}.tflite")); it.allocate_tensors()
    inp = it.get_input_details()[0]; data = x
    if inp["dtype"] == np.int8:
        scale, zero = inp["quantization"]; data = np.clip(np.round(x / scale + zero), -128, 127).astype(np.int8)
    it.set_tensor(inp["index"], data); it.invoke()
    for o in it.get_output_details():
        if o["shape"][1] == 4:
            y = it.get_tensor(o["index"])[0].astype(np.float32)
            if o["dtype"] == np.int8:
                y = (y - o["quantization"][1]) * o["quantization"][0]
            result["B_clipped_graph"][f"clipped {name} w,h"] = y[2:4, top].T.round(1).tolist()

# C. confident predictions (confidence >= 0.5) that overlap no labelled box (IoU < 0.1)
counts = {"frames": [0, 0], "plates": [0, 0]}
for path in images:
    image = np.asarray(Image.open(path).convert("RGB")); h, w = image.shape[:2]; r = min(SIZE / h, SIZE / w)
    left, top_pad = round((SIZE - round(w * r)) / 2 - 0.1), round((SIZE - round(h * r)) / 2 - 0.1)
    tensor = torch.from_numpy(np.asarray(letterbox(image=image), dtype=np.float32)[None] / 255.0).permute(0, 3, 1, 2)
    with torch.no_grad():
        raw = net(tensor)[0].numpy()[0]
    conf = torch.from_numpy(raw[4]); keep = conf >= 0.5
    xywh, conf = torch.from_numpy(raw[:4].T)[keep], conf[keep]
    xyxy = torch.cat([xywh[:, :2] - xywh[:, 2:] / 2, xywh[:, :2] + xywh[:, 2:] / 2], 1)
    xyxy = (xyxy[nms(xyxy, conf, 0.7)[:600]] - torch.tensor([left, top_pad, left, top_pad])) / r
    rows = [list(map(float, line.split())) for line in (labels_dir / f"{path.stem}.txt").read_text().splitlines() if line.strip()]
    g = torch.tensor([q[1:5] for q in rows]).reshape(-1, 4) * torch.tensor([w, h, w, h])
    g = torch.cat([g[:, :2] - g[:, 2:] / 2, g[:, :2] + g[:, 2:] / 2], 1)
    unlabelled = (box_iou(xyxy, g).max(1).values < 0.1) if len(xyxy) and len(g) else torch.ones(len(xyxy), dtype=torch.bool)
    kind = "frames" if "frame_" in path.name else "plates"
    counts[kind][0] += int(unlabelled.sum()); counts[kind][1] += len(xyxy)
result["C_missing_labels"] = {k: {"confident predictions": n, "overlapping no label": u, "share": u / max(n, 1)} for k, (u, n) in counts.items()}
json.dump(result, open(out_json, "w"), indent=1)
print(json.dumps(result, indent=1))
