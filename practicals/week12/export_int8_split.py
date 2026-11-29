"""Full-INT8 TFLite with separate box and confidence outputs (my own version of the idea behind the course exporter).

The Ultralytics ONNX model has one output that concatenates pixel box coordinates (range up to ~500) and confidences
(range 0-1); one INT8 scale cannot represent both. Here the Concat is removed so that boxes and scores are two outputs
with their own INT8 scales. Calibration: the training images, letterboxed to 224 px.

With the option "clip" the boxes are clipped to [0, 224] before quantisation (valid boxes lie in that range; without it the
box output spans about -37 ... 509 and one INT8 step is about 2 px). Output files then get the name suffix "_clip".

Usage: python export_int8_split.py <student_model.onnx> <train images dir> <output dir> [clip]   (environment variable IMGSZ: input size, default 224)
"""
import os
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper
from PIL import Image
from ultralytics.data.augment import LetterBox

onnx_path, train_dir, out_dir = (Path(a).resolve() for a in sys.argv[1:4])
SIZE = int(os.environ.get("IMGSZ", 224))
clip = "clip" in sys.argv[4:]
suffix = "_clip" if clip else ""
out_dir.mkdir(parents=True, exist_ok=True)

# 1. ONNX graph: drop the final Concat, expose its two inputs as the outputs
model = onnx.load(str(onnx_path))
n_anchors = model.graph.output[0].type.tensor_type.shape.dim[2].dim_value        # 1029 at 224 px, 3549 at 416 px
concat = next(n for n in model.graph.node if n.output[0] == model.graph.output[0].name and n.op_type == "Concat")
boxes_name, scores_name = concat.input
model.graph.node.remove(concat)
if clip:
    model.graph.initializer.extend([helper.make_tensor("clip_min", TensorProto.FLOAT, [], [0.0]),
                                    helper.make_tensor("clip_max", TensorProto.FLOAT, [], [float(SIZE)])])
    model.graph.node.append(helper.make_node("Clip", [boxes_name, "clip_min", "clip_max"], [boxes_name + "_clipped"]))
    boxes_name += "_clipped"
del model.graph.output[:]
model.graph.output.extend([helper.make_tensor_value_info(boxes_name, TensorProto.FLOAT, [1, 4, n_anchors]),
                           helper.make_tensor_value_info(scores_name, TensorProto.FLOAT, [1, 1, n_anchors])])
split_onnx = out_dir / f"student_model_split{suffix}.onnx"
onnx.save(model, str(split_onnx))

# 2. calibration images: uint8 RGB, letterboxed to SIZE x SIZE, shape (N, SIZE, SIZE, 3)
letterbox = LetterBox((SIZE, SIZE), auto=False)
images = [np.asarray(letterbox(image=np.asarray(Image.open(p).convert("RGB"))), dtype=np.uint8)
          for p in sorted(train_dir.iterdir()) if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
calibration = out_dir / f"calibration_images_uint8{suffix}.npy"
np.save(calibration, np.stack(images))
print("calibration images:", len(images))

# 3. onnx2tf, full integer quantisation (same call as Ultralytics' SavedModel export)
if not hasattr(onnx.helper, "float32_to_bfloat16"):     # removed in ONNX 1.17, still used by onnx_graphsurgeon
    onnx.helper.float32_to_bfloat16 = lambda value: int(np.float32(value).view(np.uint32)) >> 16
import onnx2tf

onnx2tf.convert(input_onnx_file_path=str(split_onnx), output_folder_path=str(out_dir / f"split{suffix}_saved_model"),
                not_use_onnxsim=True, verbosity="error", output_integer_quantized_tflite=True,
                custom_input_op_name_np_data_path=[["images", str(calibration), [[[[0, 0, 0]]]], [[[[255, 255, 255]]]]]],
                enable_batchmatmul_unfold=False, output_signaturedefs=True)
calibration.unlink()
print("done")
