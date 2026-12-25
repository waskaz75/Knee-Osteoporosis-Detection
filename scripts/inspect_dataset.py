import os
from collections import Counter

# Resolve raw_dataset relative to the script location so running from
# project root or an IDE still works correctly.
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
raw_dir = os.path.join(BASE_DIR, "raw_dataset")

if not os.path.exists(raw_dir):
    raise SystemExit(f"raw_dataset folder not found at: {raw_dir}")

class_counts = {}
extensions = Counter()

# Known common image extensions (for optional image-only reporting)
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".gif", ".bmp", ".tif", ".tiff", ".webp"}

for class_name in sorted(os.listdir(raw_dir)):
    class_path = os.path.join(raw_dir, class_name)

    if os.path.isdir(class_path):
        files = [
            f for f in os.listdir(class_path)
            if os.path.isfile(os.path.join(class_path, f))
        ]

        class_counts[class_name] = len(files)

        for f in files:
            ext = os.path.splitext(f)[1].lower()
            if ext == "":
                ext = "<no_ext>"
            extensions[ext] += 1

print("=== Class Counts ===")
for k, v in sorted(class_counts.items()):
    print(f"{k}: {v}")

print("\n=== File Types (by extension) ===")
for k, v in extensions.most_common():
    print(f"{k}: {v}")

# Also print image-specific breakdown if any image extensions are present
image_counts = {k: v for k, v in extensions.items() if k in IMAGE_EXTS}
if image_counts:
    print("\n=== Image Extensions ===")
    for k, v in sorted(image_counts.items(), key=lambda x: -x[1]):
        print(f"{k}: {v}")