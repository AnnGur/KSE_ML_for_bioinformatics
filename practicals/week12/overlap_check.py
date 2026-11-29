"""Byte-identical files between image sets (a first check for leakage; re-encoded or cropped copies are not detected).

Sets: training images, held-out validation images, the 48 Practical 7 images (out-of-distribution test) and the instructor's
188 unlabelled validation images. Files are compared by size first, then by MD5.
Usage: python overlap_check.py <colony_dataset dir> <extracted week12.rar dir> <output json>
"""
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

dataset, provided, out_json = (Path(a) for a in sys.argv[1:4])
SUFFIXES = {".jpg", ".jpeg", ".png"}
sets = {"training": dataset / "images" / "train", "held-out validation": dataset / "images" / "val",
        "Practical 7 images": dataset / "external_val" / "images", "instructor's unlabelled validation": provided / "images" / "val"}
files = {name: [p for p in sorted(folder.iterdir()) if p.suffix.lower() in SUFFIXES] for name, folder in sets.items()}
sizes = {name: defaultdict(list) for name in files}
for name, paths in files.items():
    for p in paths:
        sizes[name][p.stat().st_size].append(p)
md5 = lambda p: hashlib.md5(p.read_bytes()).hexdigest()


def identical(a, b):
    """Pairs (file in a, file in b) with identical content."""
    pairs = []
    for size, paths in sizes[a].items():
        if size in sizes[b]:
            hashes = {md5(q): q for q in sizes[b][size]}
            pairs += [(p.name, hashes[md5(p)].name) for p in paths if md5(p) in hashes]
    return pairs


result = {"set sizes": {name: len(paths) for name, paths in files.items()}}
for a, b in (("held-out validation", "training"), ("Practical 7 images", "training"), ("Practical 7 images", "held-out validation"),
             ("instructor's unlabelled validation", "training"), ("instructor's unlabelled validation", "held-out validation")):
    pairs = identical(a, b)
    result[f"{a} ~ {b}"] = {"identical files": len(pairs), "examples": pairs[:4]}
    print(f"{a:38s} vs {b:20s}: {len(pairs):3d} byte-identical files (of {len(files[a])})", flush=True)
json.dump(result, open(out_json, "w"), indent=1)
