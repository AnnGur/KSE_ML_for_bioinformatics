"""Remove from the held-out validation set every image that is byte-identical to a training image.

overlap_check.py found 5 such images (the same photo under another name). The script creates images/val_noleak and
labels/val_noleak (hard links / copies) and colonies_week12_noleak.yaml (validation = val_noleak).
Usage: python make_val_noleak.py <colony_dataset dir>
"""
import hashlib
import os
import shutil
import sys
from pathlib import Path

dataset = Path(sys.argv[1]).resolve()
md5 = lambda p: hashlib.md5(p.read_bytes()).hexdigest()
train_by_size = {}
for p in (dataset / "images" / "train").iterdir():
    train_by_size.setdefault(p.stat().st_size, []).append(p)
train_hashes = {size: {md5(p) for p in paths} for size, paths in train_by_size.items()}
(images_out, labels_out) = (dataset / "images" / "val_noleak", dataset / "labels" / "val_noleak")
images_out.mkdir(exist_ok=True); labels_out.mkdir(exist_ok=True)
dropped = []
for image in sorted((dataset / "images" / "val").iterdir()):
    if image.stat().st_size in train_hashes and md5(image) in train_hashes[image.stat().st_size]:
        dropped.append(image.name); continue
    if not (images_out / image.name).exists():
        os.link(image, images_out / image.name)
    shutil.copy2(dataset / "labels" / "val" / f"{image.stem}.txt", labels_out / f"{image.stem}.txt")
(dataset / "colonies_week12_noleak.yaml").write_text(f"path: {dataset}\ntrain: images/train\nval: images/val_noleak\nnames:\n  0: colony\n")
boxes = sum(1 for p in labels_out.glob("*.txt") for line in p.read_text().splitlines() if line.strip())
print("dropped (identical to a training image):", dropped)
print(f"val_noleak: {len(list(images_out.iterdir()))} images, {boxes} boxes, {sum(1 for p in images_out.iterdir() if p.name.startswith('prov_frame_'))} frames")
