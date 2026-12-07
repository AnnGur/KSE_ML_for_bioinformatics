"""Small Gradio app: upload a microscopy image, pick a pretrained model, see the instance masks.

Run:  python find_model_app.py      (then open the printed local URL)
Models run with their default settings, exactly as in Week_13_Homework.ipynb. Only one model is kept in memory at a time
(all four together do not fit in 8.6 GB of RAM), so switching model reloads weights.
"""
import gc
import time
from pathlib import Path

import gradio as gr
import numpy as np
from scipy.ndimage import binary_dilation
from skimage.segmentation import find_boundaries

WEEK13 = Path(__file__).resolve().parent
NAMES = {"Cellpose-SAM": "cpsam", "micro-SAM vit_b_lm": "microsam", "Meta SAM vit_b": "sam", "StarDist 2D_versatile_fluo": "stardist"}
_loaded = {"key": None, "run": None}


def to_uint8(a):
    """RGBA loses its alpha; non-8-bit images are stretched to their 1-99.8 percentile range."""
    a = np.asarray(a)
    if a.ndim == 3 and a.shape[2] == 4:
        a = a[..., :3]
    if a.dtype != np.uint8:
        lo, hi = np.percentile(a, [1, 99.8])
        a = (np.clip((a.astype(float) - lo) / max(hi - lo, 1e-9), 0, 1) * 255).astype(np.uint8)
    return a


def build(key):
    """Return a function image -> label image for one model (same calls as find_model_run.py)."""
    if key == "cpsam":
        from cellpose import models
        net = models.CellposeModel(gpu=True)
        return lambda a: net.eval(a)[0]
    if key == "microsam":
        from micro_sam.v1.automatic_segmentation import automatic_instance_segmentation, get_predictor_and_segmenter
        predictor, segmenter = get_predictor_and_segmenter(model_type="vit_b_lm", segmentation_mode="ais")
        return lambda a: automatic_instance_segmentation(predictor, segmenter, input_path=a, ndim=2, verbose=False)
    if key == "sam":
        from segment_anything import SamAutomaticMaskGenerator, sam_model_registry
        weights = WEEK13 / "weights" / "sam_vit_b_01ec64.pth"
        if not weights.exists():
            raise gr.Error(f"Meta SAM weights not found: download sam_vit_b_01ec64.pth into {weights.parent}")
        generator = SamAutomaticMaskGenerator(sam_model_registry["vit_b"](checkpoint=weights), points_per_batch=8)

        def run(a):
            found = generator.generate(a if a.ndim == 3 else np.stack([a] * 3, -1))
            m = np.zeros(a.shape[:2], np.int32)
            for i, r in enumerate(sorted(found, key=lambda r: -r["area"]), 1):
                m[r["segmentation"]] = i
            return m
        return run
    from csbdeep.utils import normalize
    from stardist.models import StarDist2D
    net = StarDist2D.from_pretrained("2D_versatile_fluo")
    return lambda a: net.predict_instances(normalize(a.mean(-1).astype(np.uint8) if a.ndim == 3 else a, 1, 99.8))[0]


def segment(image, model_name):
    if image is None:
        raise gr.Error("Upload an image first.")
    key = NAMES[model_name]
    if _loaded["key"] != key:
        _loaded["run"] = None
        gc.collect()
        try:
            import torch
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()
        except ImportError:
            pass
        _loaded.update(key=key, run=build(key))
    a = to_uint8(image)
    t = time.time()
    masks = np.asarray(_loaded["run"](a)).astype(np.int32)
    seconds = time.time() - t
    rgb = np.stack([a] * 3, -1) if a.ndim == 2 else a.copy()
    edge = binary_dilation(find_boundaries(masks), iterations=max(1, max(a.shape[:2]) // 700))
    rgb[edge] = (255, 0, 0)
    return rgb, f"{model_name}: {int(masks.max())} objects, {seconds:.1f} s on {a.shape[1]} x {a.shape[0]} px (default settings, no training)"


demo = gr.Interface(
    fn=segment,
    inputs=[gr.Image(label="Microscopy image", type="numpy"), gr.Dropdown(list(NAMES), value="micro-SAM vit_b_lm", label="Pretrained model")],
    outputs=[gr.Image(label="Mask outlines (red)"), gr.Textbox(label="Result")],
    title="Find me a model: pretrained instance segmentation",
    description="Runs a pretrained model as-is on the uploaded image. Counts say nothing about correctness: check the outlines. "
                "Large images take minutes on a laptop (see timings in Week_13_Homework.ipynb).",
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch()
