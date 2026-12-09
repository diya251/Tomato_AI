"""Copy tomato classes from PlantVillage into train/val/test folders (70/15/15).
Usage: python prepare_data.py --src /path/to/plantvillage/color --dst data
Add your own field images as extra folders inside src (named Tomato___<class>)
so they are split together with PlantVillage."""
import argparse, random, shutil
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True)
ap.add_argument("--dst", default="data")
ap.add_argument("--seed", type=int, default=42)
a = ap.parse_args()
random.seed(a.seed)
exts = {".jpg", ".jpeg", ".png"}
classes = [d for d in sorted(Path(a.src).iterdir()) if d.is_dir() and d.name.lower().startswith("tomato")]
assert classes, "No folders starting with 'Tomato' found in --src"
for c in classes:
    imgs = [p for p in c.iterdir() if p.suffix.lower() in exts]
    random.shuffle(imgs)
    n = len(imgs); n_tr, n_va = int(.7*n), int(.15*n)
    parts = {"train": imgs[:n_tr], "val": imgs[n_tr:n_tr+n_va], "test": imgs[n_tr+n_va:]}
    for split, files in parts.items():
        out = Path(a.dst)/split/c.name; out.mkdir(parents=True, exist_ok=True)
        for f in files: shutil.copy(f, out/f.name)
    print(f"{c.name}: {n} images")
print("Done ->", a.dst)
