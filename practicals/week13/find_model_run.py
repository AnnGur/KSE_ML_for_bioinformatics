"""Run one pretrained model with its default settings on the four Week 13 images; save masks and time.

Usage: python find_model_run.py <cpsam|microsam|sam|stardist>
Each model runs in its own process (called from the notebook) because all four together do not fit in 8.6 GB of RAM.
"""
import json, sys, time
from pathlib import Path
import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
WEEK13 = Path(__file__).resolve().parent
HT, OUT = WEEK13 / "hometask", WEEK13 / "find_model_outputs"
OUT.mkdir(exist_ok=True)
FILES = {"plate": "plate.jpg", "confocal": "confocal.tif", "cells16": "thats not a bug, we have some cells in there.tif", "organoid": "organoid.png"}


def load(name):
    """RGB or grey uint8; the 16-bit image is stretched to its 1-99.8 percentile range, RGBA loses its alpha."""
    a = np.asarray(Image.open(HT / FILES[name]))
    if a.ndim == 3 and a.shape[2] == 4:
        a = a[..., :3]
    if a.dtype != np.uint8:
        lo, hi = np.percentile(a, [1, 99.8])
        a = (np.clip((a.astype(float) - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)
    return a


def save(model, name, masks, seconds):
    np.savez_compressed(OUT / f"{model}_{name}.npz", masks=np.asarray(masks).astype(np.int32))
    times = json.load(open(OUT / "times.json")) if (OUT / "times.json").exists() else {}
    times[f"{model}/{name}"] = round(seconds, 1)
    json.dump(times, open(OUT / "times.json", "w"), indent=1)
    print(f"{model:9s} {name:9s} objects: {int(np.asarray(masks).max()):4d}   time {seconds:6.1f} s", flush=True)


model = sys.argv[1]
if model == "cpsam":                    # Cellpose-SAM: model.eval(image) with defaults (no diameter, no channels)
    from cellpose import models
    net = models.CellposeModel(gpu=True)
    run = lambda a, n: net.eval(a)[0]
elif model == "microsam":               # micro-SAM vit_b_lm: automatic instance segmentation (AIS), whole image
    from micro_sam.v1.automatic_segmentation import get_predictor_and_segmenter, automatic_instance_segmentation
    predictor, segmenter = get_predictor_and_segmenter(model_type="vit_b_lm", segmentation_mode="ais")
    run = lambda a, n: automatic_instance_segmentation(predictor, segmenter, input_path=a, ndim=2, verbose=False)
elif model == "sam":                    # Meta SAM vit_b: automatic mask generator, defaults; overlapping masks painted largest first
    from segment_anything import sam_model_registry, SamAutomaticMaskGenerator
    sam = sam_model_registry["vit_b"](checkpoint=WEEK13 / "weights" / "sam_vit_b_01ec64.pth")
    generator = SamAutomaticMaskGenerator(sam, points_per_batch=8)      # batch size changes memory use, not the result

    def run(a, n):
        found = generator.generate(a if a.ndim == 3 else np.stack([a] * 3, -1))
        m = np.zeros(a.shape[:2], np.int32)
        for i, r in enumerate(sorted(found, key=lambda r: -r["area"]), 1):
            m[r["segmentation"]] = i
        return m
elif model == "stardist":               # StarDist 2D_versatile_fluo: one channel, percentile-normalised; blue channel for the confocal image
    from stardist.models import StarDist2D
    from csbdeep.utils import normalize
    net = StarDist2D.from_pretrained("2D_versatile_fluo")
    run = lambda a, n: net.predict_instances(normalize(a[..., 2] if n == "confocal" else (a.mean(-1).astype(np.uint8) if a.ndim == 3 else a), 1, 99.8))[0]
else:
    sys.exit("unknown model")

for n in FILES:
    a = load(n)
    t = time.time()
    m = run(a, n)
    save(model, n, m, time.time() - t)
