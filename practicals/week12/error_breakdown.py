"""Where does the original model fail? Recall and precision (IoU 0.5, confidence 0.10) of the PyTorch checkpoint on the validation
images, split by image type, by number of labelled colonies and by colony size (shorter box side at 224 px).

Usage: python error_breakdown.py <checkpoint.pt> <images dir> <labels dir> <output json>
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.ops import box_iou, nms
from ultralytics import YOLO
from ultralytics.data.augment import LetterBox

checkpoint, images_dir, labels_dir, out_json = (Path(a) for a in sys.argv[1:5])
SIZE = 224
torch.set_num_threads(2)
letterbox = LetterBox((SIZE, SIZE), auto=False)
model = YOLO(str(checkpoint)).model.eval()


def predict_and_labels(path):
    image = np.asarray(Image.open(path).convert("RGB")); h, w = image.shape[:2]; r = min(SIZE / h, SIZE / w)
    left, top = round((SIZE - round(w * r)) / 2 - 0.1), round((SIZE - round(h * r)) / 2 - 0.1)
    x = torch.from_numpy(np.asarray(letterbox(image=image), dtype=np.float32)[None] / 255.0).permute(0, 3, 1, 2)
    with torch.no_grad():
        raw = model(x)[0].numpy()[0]
    conf = torch.from_numpy(raw[4]); keep = conf >= 0.10
    xywh, conf = torch.from_numpy(raw[:4].T)[keep], conf[keep]
    xyxy = torch.cat([xywh[:, :2] - xywh[:, 2:] / 2, xywh[:, :2] + xywh[:, 2:] / 2], 1)
    xyxy = (xyxy[nms(xyxy, conf, 0.7)[:600]] - torch.tensor([left, top, left, top])) / r
    rows = [list(map(float, line.split())) for line in (labels_dir / f"{path.stem}.txt").read_text().splitlines() if line.strip()]
    g = torch.tensor([q[1:5] for q in rows]).reshape(-1, 4) * torch.tensor([w, h, w, h])
    sides = [min(q[3] * w, q[4] * h) * SIZE / max(w, h) for q in rows]
    return xyxy, torch.cat([g[:, :2] - g[:, 2:] / 2, g[:, :2] + g[:, 2:] / 2], 1), float(np.median(sides)) if sides else float("nan")


def matched(g, p):
    if len(g) == 0 or len(p) == 0:
        return 0
    iou = box_iou(g, p).numpy(); pairs = np.argwhere(iou >= 0.5); pairs = pairs[np.argsort(-iou[pairs[:, 0], pairs[:, 1]])]
    _, first = np.unique(pairs[:, 1], return_index=True); pairs = pairs[np.sort(first)]
    _, first = np.unique(pairs[:, 0], return_index=True)
    return len(pairs[np.sort(first)])


rows = []
for path in sorted(images_dir.iterdir()):
    pred, gt, side = predict_and_labels(path)
    rows.append({"image": path.name, "type": "frame" if "frame_" in path.name else "plate", "gt": len(gt), "pred": len(pred),
                 "tp": matched(gt, pred), "median_side_px": side})


def summary(label, selected):
    gt, pred, tp = (sum(r[k] for r in selected) for k in ("gt", "pred", "tp"))
    return {"subset": label, "images": len(selected), "labelled colonies": gt, "recall": tp / max(gt, 1), "precision": tp / max(pred, 1)}


table = [summary("all validation images", rows), summary("video frames", [r for r in rows if r["type"] == "frame"]),
         summary("plates", [r for r in rows if r["type"] == "plate"])]
table += [summary(f"images with {lo}-{hi} labelled colonies", [r for r in rows if lo <= r["gt"] < hi]) for lo, hi in ((0, 20), (20, 100), (100, 400), (400, 5000))]
table += [summary(f"median colony side {lo}-{hi} px (at 224)", [r for r in rows if lo <= r["median_side_px"] < hi]) for lo, hi in ((0, 2.5), (2.5, 4), (4, 8), (8, 999))]
json.dump({"table": table, "images": rows}, open(out_json, "w"), indent=1)
for entry in table:
    print(entry)
