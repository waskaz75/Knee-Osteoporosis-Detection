import os
import shutil
import random
from collections import Counter

try:
    from sklearn.model_selection import train_test_split
    _have_sklearn = True
except Exception:
    _have_sklearn = False

# Anchor dataset paths to the project root (script's parent directory)
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
raw_dir = os.path.join(BASE_DIR, "raw_dataset")
output_dir = os.path.join(BASE_DIR, "dataset")

if not os.path.exists(raw_dir):
    raise SystemExit(f"raw_dataset not found at: {raw_dir}")

os.makedirs(output_dir, exist_ok=True)

classes = sorted([d for d in os.listdir(raw_dir) if os.path.isdir(os.path.join(raw_dir, d))])

for cls in classes:
    cls_path = os.path.join(raw_dir, cls)

    images = sorted([
        f for f in os.listdir(cls_path)
        if os.path.isfile(os.path.join(cls_path, f))
    ])

    if not images:
        continue

    if _have_sklearn:
        train_files, temp_files = train_test_split(images, test_size=0.30, random_state=42)
        val_files, test_files = train_test_split(temp_files, test_size=0.50, random_state=42)
    else:
        # Fallback when sklearn isn't installed: deterministic shuffle + split
        rnd = images[:]
        random.Random(42).shuffle(rnd)
        n_total = len(rnd)
        n_testval = int(round(n_total * 0.30))
        n_train = n_total - n_testval
        n_val = n_testval // 2
        n_test = n_testval - n_val
        train_files = rnd[:n_train]
        val_files = rnd[n_train:n_train + n_val]
        test_files = rnd[n_train + n_val:]

    for split_name, split_files in [("train", train_files), ("val", val_files), ("test", test_files)]:
        split_cls_dir = os.path.join(output_dir, split_name, cls)
        os.makedirs(split_cls_dir, exist_ok=True)

        for fname in split_files:
            src = os.path.join(cls_path, fname)
            dst = os.path.join(split_cls_dir, fname)
            shutil.copy2(src, dst)

print("Dataset split complete.")