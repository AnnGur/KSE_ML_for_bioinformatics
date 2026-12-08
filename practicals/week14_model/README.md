# Week 14 model: YOLO11n colony detector (Week 12 checkpoint)

| File | Input | Use |
|---|---|---|
| `yolo11n_colony_224_int8_split.tflite` | 224, INT8, boxes and scores as separate outputs | ESP32 board model (the firmware contract) |
| `yolo11n_colony_224_fp16.tflite` | 224, FP16 | desktop comparison |
| `yolo11n_colony_416_fp16.tflite`, `yolo11n_colony_416_int8_split.tflite` | 416 | do not fit the firmware (224 only) |

Source: `practicals/week12/runs/yolo11n_224_heldout/best.pt`, calibrated on the Week 12 validation set. The 224 files were made with the lab's `export_yolo11n_esp32.py` plus one added line (`self._loaded = loaded`) because the stock script fails at `tf.saved_model.save`. The C header (`..._model.h`, 17 MiB) is not committed; regenerate it with the exporter.

Held-out accuracy from Week 12 (57 images): 224 FP16 mAP50 0.27, 224 INT8 split 0.074; 416 FP16 0.545, 416 INT8 split 0.177. The 224 INT8 file itself was not re-evaluated.
