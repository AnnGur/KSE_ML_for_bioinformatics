"""Compare the original YOLO11n (PyTorch) with its TFLite FP32 / FP16 / INT8 versions on a labelled validation set.

Every model gets the same preprocessing (letterbox to 224 px) and the same decoding (confidence filter + NMS), so only the
network differs; Ultralytics' own TFLite loader is not used (it scaled the boxes twice for these files).
Output: compression_results.json (+ figures of selected images in compression_figures/).

Usage: python evaluate_compression.py <artifact dir> <images dir> <labels dir> <output dir>
Without label files only the detections, confidences and agreement with the original are computed (no mAP / precision / recall).
Environment: IMGSZ (default 224) and RESIZE (linear or area).
"""
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
try:
    from ai_edge_litert.interpreter import Interpreter
except ImportError:                                  # fall back to TensorFlow's (deprecated) interpreter
    from tensorflow.lite.python.interpreter import Interpreter
from PIL import Image, ImageDraw
from torchvision.ops import box_iou, nms
from ultralytics import YOLO
from ultralytics.data.augment import LetterBox
from ultralytics.utils.metrics import ap_per_class

artifacts, images_dir, labels_dir, out_dir = (Path(a).resolve() for a in sys.argv[1:5])
SIZE, NMS_IOU, MAX_DET = int(os.environ.get("IMGSZ", 224)), 0.7, 600           # IMGSZ: input size of the exported models
RESIZE = os.environ.get("RESIZE", "linear")             # "linear": Ultralytics LetterBox (bilinear); "area": cv2.INTER_AREA, as in Ultralytics' validation loader
torch.set_num_threads(1)
saved = artifacts / "student_model_saved_model"
images = sorted(p for p in images_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
letterbox = LetterBox((SIZE, SIZE), auto=False)


def load_image(path):
    """Letterboxed RGB image in [0, 1] (1, SIZE, SIZE, 3), the scale and the pad needed to map boxes back, and the size."""
    image = np.asarray(Image.open(path).convert("RGB"))
    h, w = image.shape[:2]
    r = min(SIZE / h, SIZE / w)
    nw, nh = round(w * r), round(h * r)
    left, top = round((SIZE - nw) / 2 - 0.1), round((SIZE - nh) / 2 - 0.1)
    if RESIZE == "area":
        padded = np.full((SIZE, SIZE, 3), 114, np.uint8); padded[top:top + nh, left:left + nw] = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_AREA)
    else:
        padded = letterbox(image=image)
    return np.asarray(padded, dtype=np.float32)[None] / 255.0, (r, left, top), (w, h)


def torch_runner(path):
    model = YOLO(str(path)).model.eval()
    def run(x):
        with torch.no_grad():
            return model(torch.from_numpy(x).permute(0, 3, 1, 2))[0].numpy()[0]            # (5, 1029): xywh pixels, conf
    return run


def tflite_runner(path):
    interpreter = Interpreter(model_path=str(path), num_threads=1); interpreter.allocate_tensors()
    inp, outs = interpreter.get_input_details()[0], interpreter.get_output_details()
    def run(x):
        if inp["dtype"] == np.int8:
            scale, zero = inp["quantization"]; x = np.clip(np.round(x / scale + zero), -128, 127).astype(np.int8)
        interpreter.set_tensor(inp["index"], x); interpreter.invoke()
        parts = []
        for o in outs:
            y = interpreter.get_tensor(o["index"])[0].astype(np.float32)
            if o["dtype"] == np.int8:
                scale, zero = o["quantization"]; y = (y - zero) * scale
            parts.append(y)
        return np.concatenate(sorted(parts, key=lambda p: -p.shape[0]), axis=0)             # boxes (4, N) then scores (1, N)
    return run


def decode(raw, mapping, size, conf_min):
    """xywh (letterbox pixels) + confidence -> NMS -> xyxy in original image pixels."""
    conf = torch.from_numpy(raw[4]); keep = conf >= conf_min
    xywh = torch.from_numpy(raw[:4].T)[keep]; conf = conf[keep]
    xyxy = torch.cat([xywh[:, :2] - xywh[:, 2:] / 2, xywh[:, :2] + xywh[:, 2:] / 2], dim=1)
    kept = nms(xyxy, conf, NMS_IOU)[:MAX_DET]
    r, left, top = mapping
    xyxy = (xyxy[kept] - torch.tensor([left, top, left, top])) / r
    xyxy[:, [0, 2]] = xyxy[:, [0, 2]].clamp(0, size[0]); xyxy[:, [1, 3]] = xyxy[:, [1, 3]].clamp(0, size[1])
    return xyxy, conf[kept]


def ground_truth(path, size):
    label = labels_dir / (path.stem + ".txt")
    rows = [list(map(float, l.split())) for l in label.read_text().split("\n") if l.strip()] if label.exists() else []
    g = torch.tensor([r[1:5] for r in rows]).reshape(-1, 4) * torch.tensor([size[0], size[1], size[0], size[1]])
    return torch.cat([g[:, :2] - g[:, 2:] / 2, g[:, :2] + g[:, 2:] / 2], dim=1)


def match(iou, threshold):
    """Greedy one-to-one matching on an IoU matrix (rows: references, columns: predictions); returns (ref, pred) pairs."""
    pairs = np.argwhere(iou.numpy() >= threshold)
    pairs = pairs[np.argsort(-iou.numpy()[pairs[:, 0], pairs[:, 1]])]
    _, first = np.unique(pairs[:, 1], return_index=True); pairs = pairs[np.sort(first)]
    _, first = np.unique(pairs[:, 0], return_index=True); return pairs[np.sort(first)]


files = {"original (PyTorch FP32)": artifacts / "student_model.pt", "TFLite FP32": saved / "student_model_float32.tflite",
         "TFLite FP16": saved / "student_model_float16.tflite", "TFLite INT8, one output": saved / "student_model_full_integer_quant.tflite",
         "TFLite INT8, split outputs": artifacts / "split_saved_model" / "student_model_split_full_integer_quant.tflite",
         "TFLite INT8, split outputs, clipped boxes": artifacts / "split_clip_saved_model" / "student_model_split_clip_full_integer_quant.tflite"}
models = {name: (torch_runner if name.startswith("original") else tflite_runner)(path) for name, path in files.items() if path.exists()}
files = {name: files[name] for name in models}
prepared = [(p, *load_image(p)) for p in images]
gts = {p.name: ground_truth(p, size) for p, _, _, size in prepared}
n_gt = sum(len(g) for g in gts.values())

def subset_metrics(raw, items):
    """mAP50 / mAP50-95 and precision / recall at IoU 0.5 for fixed confidence thresholds, for the given images."""
    n = sum(len(gts[p.name]) for p, _, _, _ in items)
    tp, conf_all = [], []                         # AP: every prediction with conf >= 0.001, TP flags for IoU 0.5 ... 0.95
    for p, _, mapping, size in items:
        boxes, conf = decode(raw[p.name], mapping, size, 0.001)
        flags = np.zeros((len(boxes), 10), dtype=bool)
        if len(boxes) and len(gts[p.name]):
            iou = box_iou(gts[p.name], boxes)
            for k, t in enumerate(np.linspace(0.5, 0.95, 10)):
                flags[match(iou, t)[:, 1], k] = True
        tp.append(flags); conf_all.append(conf.numpy())
    ap = ap_per_class(np.concatenate(tp), np.concatenate(conf_all), np.zeros(sum(len(f) for f in tp)), np.zeros(n))[5]
    out, kept = {"images": len(items), "gt_boxes": n, "mAP50": float(ap[:, 0].mean()), "mAP50-95": float(ap.mean())}, {}
    for conf_min in (0.10, 0.25):
        tp_n = fp_n = 0
        for p, _, mapping, size in items:
            boxes, conf = decode(raw[p.name], mapping, size, conf_min)
            found = len(match(box_iou(gts[p.name], boxes), 0.5)) if len(boxes) and len(gts[p.name]) else 0
            tp_n += found; fp_n += len(boxes) - found
            if conf_min == 0.10:
                kept[p.name] = (boxes.numpy(), conf.numpy())
        precision, recall = tp_n / max(tp_n + fp_n, 1), tp_n / n
        out[f"precision@{conf_min}"], out[f"recall@{conf_min}"] = precision, recall
        out[f"f1@{conf_min}"] = 2 * precision * recall / max(precision + recall, 1e-9)
    return out, kept


def predictions_at(raw, items, conf_min=0.10):
    """Decoded boxes and confidences per image at a fixed confidence threshold."""
    out = {}
    for p, _, mapping, size in items:
        boxes, conf = decode(raw[p.name], mapping, size, conf_min); out[p.name] = (boxes.numpy(), conf.numpy())
    return out


is_frame = lambda item: item[0].name.startswith("prov_frame_")          # video frames of the provided data
results, predictions = {}, {}
for name, run in models.items():
    for _, x, _, _ in prepared[:3]:
        run(x)                                                                              # warm-up
    raw, times = {}, []
    for p, x, _, _ in prepared:
        start = time.perf_counter(); raw[p.name] = run(x); times.append((time.perf_counter() - start) * 1000)
    predictions[name] = predictions_at(raw, prepared)
    metrics = subset_metrics(raw, prepared)[0] if n_gt else {}                              # no labels: no mAP / precision / recall
    row = {"file": str(files[name].relative_to(artifacts)), "size_mib": files[name].stat().st_size / 1024 ** 2,
           "inference_ms_per_image": float(np.mean(times)), **metrics}
    frames, others = [it for it in prepared if is_frame(it)], [it for it in prepared if not is_frame(it)]
    if n_gt and frames and others:                                                          # frames and plates separately
        row["subsets"] = {"frames": subset_metrics(raw, frames)[0], "plates": subset_metrics(raw, others)[0]}
    all_conf = np.concatenate([c for _, c in predictions[name].values()])
    row["detections_per_image@0.10"] = float(np.mean([len(c) for _, c in predictions[name].values()]))
    row["mean_confidence@0.10"] = float(all_conf.mean()) if len(all_conf) else None
    results[name] = row
    print(name, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items() if k not in ("file", "subsets")}, flush=True)


# agreement with the original at confidence 0.10: boxes matched at IoU 0.5
base = predictions["original (PyTorch FP32)"]; agreement = {}
for name in list(models)[1:]:
    rows = {}
    for p in images:
        (b, cb), (c, cc) = base[p.name], predictions[name][p.name]
        pairs = match(box_iou(torch.from_numpy(b), torch.from_numpy(c)), 0.5) if len(b) and len(c) else np.zeros((0, 2), int)
        rows[p.name] = {"original": len(b), "compressed": len(c), "matched": len(pairs),
                        "conf_original": [float(cb[i]) for i, _ in pairs], "conf_compressed": [float(cc[j]) for _, j in pairs]}
    agreement[name] = rows
    tot = lambda key: sum(r[key] for r in rows.values())
    results[name]["agreement_f1_with_original"] = 2 * tot("matched") / max(tot("original") + tot("compressed"), 1)
    delta = np.concatenate([np.array(r["conf_compressed"]) - np.array(r["conf_original"]) for r in rows.values()])
    results[name]["mean_confidence_change_of_matched"] = float(delta.mean()) if len(delta) else None
    print(name, "agreement with the original:", round(results[name]["agreement_f1_with_original"], 3), flush=True)

out_dir.mkdir(parents=True, exist_ok=True)
json.dump({"imgsz": SIZE, "gt_boxes": n_gt, "models": results, "agreement": agreement,
           "images": [p.name for p in images]}, open(out_dir / "compression_results.json", "w"), indent=1)

# figures: original | FP16 | INT8 (split outputs); images chosen from the agreement of INT8 (split) with the original
fig_dir = out_dir / "compression_figures"; fig_dir.mkdir(exist_ok=True)
split = agreement["TFLite INT8, split outputs"]
def agreement_of(r):
    return 2 * r["matched"] / (r["original"] + r["compressed"]) if r["original"] + r["compressed"] else None
scored = sorted((agreement_of(r), n) for n, r in split.items() if agreement_of(r) is not None and r["original"] >= 3)
chosen = {"preserved": [n for _, n in scored[-2:]], "changed": [n for _, n in scored[:3]]}
json.dump(chosen, open(fig_dir / "chosen_images.json", "w"))
for kind, names in chosen.items():
    for name in names:
        panels = []
        for model_name in ("original (PyTorch FP32)", "TFLite FP16", "TFLite INT8, split outputs"):
            image = Image.open(images_dir / name).convert("RGB"); draw = ImageDraw.Draw(image)
            boxes, conf = predictions[model_name][name]
            for (x1, y1, x2, y2), c in zip(boxes, conf):
                draw.rectangle([x1, y1, x2, y2], outline=(255, 0, 0), width=max(2, image.width // 300))
            draw.text((8, 8), f"{model_name}: {len(boxes)} boxes", fill=(255, 255, 0))
            panels.append(image.resize((448, round(448 * image.height / image.width))))
        canvas = Image.new("RGB", (448 * 3, max(p.height for p in panels)))
        for k, panel in enumerate(panels):
            canvas.paste(panel, (448 * k, 0))
        canvas.save(fig_dir / f"{kind}_{Path(name).stem}.png")
print("saved", out_dir / "compression_results.json", "and", len(list(fig_dir.glob('*.png'))), "figures")
