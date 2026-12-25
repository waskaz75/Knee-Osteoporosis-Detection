import os
from collections import defaultdict

# Anchor dataset dir to project root (script's parent directory)
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
dataset_dir = os.path.join(BASE_DIR, "dataset")

SPLITS = ["train", "val", "test"]

split_counts = {s: defaultdict(int) for s in SPLITS}
total_counts = defaultdict(int)

# Verify split directories exist
missing_splits = [s for s in SPLITS if not os.path.isdir(os.path.join(dataset_dir, s))]
if missing_splits:
    raise SystemExit(f"Missing split directories in {dataset_dir}: {missing_splits}")

# Collect classes across splits
all_classes = set()
for s in SPLITS:
    split_path = os.path.join(dataset_dir, s)
    for name in sorted(os.listdir(split_path)):
        cls_path = os.path.join(split_path, name)
        if os.path.isdir(cls_path):
            all_classes.add(name)
            files = [f for f in os.listdir(cls_path) if os.path.isfile(os.path.join(cls_path, f))]
            split_counts[s][name] = len(files)
            total_counts[name] += len(files)

print("=== Split Counts ===")
for s in SPLITS:
    print(f"\n{s.upper()}:")
    for cls in sorted(all_classes):
        print(f"  {cls}: {split_counts[s].get(cls, 0)}")

print("\n=== Total Across Splits ===")
for cls in sorted(all_classes):
    print(f"  {cls}: {total_counts.get(cls, 0)}")

print("\n=== Per-class percentages (expected 70/15/15) ===")
for cls in sorted(all_classes):
    tot = total_counts.get(cls, 0)
    if tot == 0:
        print(f"  {cls}: no files found")
        continue

    tr = split_counts["train"].get(cls, 0)
    va = split_counts["val"].get(cls, 0)
    te = split_counts["test"].get(cls, 0)

    p_tr = tr / tot * 100
    p_va = va / tot * 100
    p_te = te / tot * 100

    # Compute expected counts (rounding) and mismatches
    exp_tr = round(tot * 0.70)
    exp_va = round(tot * 0.15)
    exp_te = tot - exp_tr - exp_va

    mismatch = []
    if tr != exp_tr:
        mismatch.append(f"train {tr}!={exp_tr}")
    if va != exp_va:
        mismatch.append(f"val {va}!={exp_va}")
    if te != exp_te:
        mismatch.append(f"test {te}!={exp_te}")

    print(f"  {cls}: total={tot}, train={tr} ({p_tr:.1f}%), val={va} ({p_va:.1f}%), test={te} ({p_te:.1f}%)")
    if mismatch:
        print(f"    MISMATCH: {'; '.join(mismatch)}")