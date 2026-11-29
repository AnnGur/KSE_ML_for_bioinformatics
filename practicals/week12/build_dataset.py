"""Build the week 12 colony dataset in Ultralytics layout.

Sources
  provided : the instructor's labelled images (week12.rar: images/train that have a file in merged_labels); 186 of the 286 are
             consecutive video frames (frame_N), the rest are plates. The instructor's 188 validation images have no labels.
  cvat     : my 28 CVAT-annotated week 7 images (labelled_images_week7_cvat/), always training data
  week7val : the 48 labelled validation images of Practical 7, used only as an out-of-distribution check

Split of the provided images (to avoid near-duplicate leakage)
  frames : the last 20% of the frame indices form the validation block; the 5 frames before the cut are dropped
  plates : grouped by name (WIN_<date> files together); every 5th group goes to validation
Provided training images without a label file are left out (they may simply be unlabelled).

Usage: python build_dataset.py <extracted week12.rar dir> <week7 ultralytics_ready dir> <output dir>
"""
import os
import re
import shutil
import sys
from pathlib import Path

provided, week7_ready, out = (Path(a).resolve() for a in sys.argv[1:4])
cvat = Path(__file__).resolve().parent / "labelled_images_week7_cvat"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def place(image, label, images_dir, labels_dir, prefix):
    """Hard-link the image (copy if that fails) and copy its label under a source-specific name."""
    name = f"{prefix}_{image.name}"
    destination = images_dir / name
    if not destination.exists():
        try:
            os.link(image, destination)
        except OSError:
            shutil.copy2(image, destination)
    shutil.copy2(label, labels_dir / f"{Path(name).stem}.txt")


layout = {"train": (out / "images" / "train", out / "labels" / "train"), "val": (out / "images" / "val", out / "labels" / "val"),
          "week7val": (out / "external_val" / "images", out / "external_val" / "labels")}
for images_dir, labels_dir in layout.values():
    images_dir.mkdir(parents=True, exist_ok=True); labels_dir.mkdir(parents=True, exist_ok=True)

labelled = [p for p in sorted((provided / "images" / "train").iterdir())
            if p.suffix.lower() in IMAGE_SUFFIXES and (provided / "merged_labels" / f"{p.stem}.txt").exists()]
frames = sorted((p for p in labelled if p.stem.startswith("frame_")), key=lambda p: int(re.search(r"\d+", p.stem).group()))
plates = [p for p in labelled if not p.stem.startswith("frame_")]

cut = int(len(frames) * 0.8)
assignment = {p: "train" for p in frames[:cut - 5]} | {p: "val" for p in frames[cut:]}          # frames cut-5 .. cut-1 are dropped
group = lambda p: re.match(r"WIN_\d{8}", p.stem).group() if p.stem.startswith("WIN_") else p.stem
groups = sorted({group(p) for p in plates})
val_groups = set(groups[::5])
assignment |= {p: ("val" if group(p) in val_groups else "train") for p in plates}

for image, split in assignment.items():
    place(image, provided / "merged_labels" / f"{image.stem}.txt", *layout[split], "prov")
for image in sorted((cvat / "images").iterdir()):
    place(image, cvat / "labels" / f"{image.stem}.txt", *layout["train"], "cvat")
for image in sorted((week7_ready / "images" / "val").iterdir()):
    place(image, week7_ready / "labels" / "val" / f"{image.stem}.txt", *layout["week7val"], "w7val")

(out / "colonies_week12.yaml").write_text(f"path: {out}\ntrain: images/train\nval: images/val\nnames:\n  0: colony\n")
(out / "colonies_week7val.yaml").write_text(f"path: {out}\ntrain: images/train\nval: external_val/images\nnames:\n  0: colony\n")
print(f"provided labelled images: {len(labelled)} ({len(frames)} frames, {len(plates)} plates); dropped as buffer: 5; "
      f"without label (skipped): {len([p for p in (provided / 'images' / 'train').iterdir() if p.suffix.lower() in IMAGE_SUFFIXES]) - len(labelled)}")
for name, (images_dir, labels_dir) in layout.items():
    labels = list(labels_dir.glob("*.txt"))
    boxes = sum(1 for p in labels for line in p.read_text().splitlines() if line.strip())
    print(f"{name}: {len(list(images_dir.iterdir()))} images, {boxes} boxes")
