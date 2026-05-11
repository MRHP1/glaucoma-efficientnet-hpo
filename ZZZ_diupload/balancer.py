import os
import random
from pathlib import Path
import shutil

# === CONFIGURATION ===
SEED = 752817  # ← fixed seed for reproducibility
random.seed(SEED)

DATASET_DIR = Path("Glaucoma-datasets/combined/original")
GLAUCOMA_DIR = DATASET_DIR / "Glaucoma"
NON_GLAUCOMA_DIR = DATASET_DIR / "Non-Glaucoma"

TARGET_COUNT = len(os.listdir(GLAUCOMA_DIR))

# === READ FILES ===
non_glaucoma_files = sorted(NON_GLAUCOMA_DIR.glob("*.*"))  # sorted for determinism
print(f"[INFO] Glaucoma images   : {TARGET_COUNT}")
print(f"[INFO] Non-Glaucoma imgs : {len(non_glaucoma_files)}")

# === CHECK ===
if len(non_glaucoma_files) <= TARGET_COUNT:
    print("[OK] Dataset already balanced or smaller for Non-Glaucoma.")
else:
    # number to delete
    to_delete = len(non_glaucoma_files) - TARGET_COUNT
    print(f"[ACTION] Deleting {to_delete} random Non-Glaucoma images...")

    # choose random files to delete (deterministic because of seed)
    delete_files = random.sample(non_glaucoma_files, to_delete)

    for f in delete_files:
        try:
            os.remove(f)
            print(f"Deleted: {f.name}")
        except Exception as e:
            print(f"[WARN] Could not delete {f.name}: {e}")

    print("[DONE] Dataset balanced successfully!")

# === VERIFY ===
print(f"Final counts:")
print(f"  Glaucoma     : {len(os.listdir(GLAUCOMA_DIR))}")
print(f"  Non-Glaucoma : {len(os.listdir(NON_GLAUCOMA_DIR))}")
