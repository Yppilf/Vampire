import os
import shutil
import numpy as np
import pandas as pd
from tqdm import tqdm


# ============================================================
# CONFIG
# ============================================================

input_root = "/scratch/s4950836/blind_test_spectra_multicomponent"

pos_folder = os.path.join(input_root, "positives")
neg_folder = os.path.join(input_root, "negatives")

shuffle_folder = os.path.join(input_root, "blind_shuffle")
os.makedirs(shuffle_folder, exist_ok=True)

output_csv = os.path.join(shuffle_folder, "blind_mapping.csv")

# Optional reproducibility
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)


# ============================================================
# Collect files
# ============================================================

pos_files = [
    ("positive", f, os.path.join(pos_folder, f))
    for f in os.listdir(pos_folder)
    if f.endswith(".npz")
]

neg_files = [
    ("negative", f, os.path.join(neg_folder, f))
    for f in os.listdir(neg_folder)
    if f.endswith(".npz")
]

all_files = pos_files + neg_files

print(f"Found:")
print(f"  {len(pos_files)} positives")
print(f"  {len(neg_files)} negatives")
print(f"  {len(all_files)} total")


# ============================================================
# Shuffle
# ============================================================

indices = np.arange(len(all_files))
np.random.shuffle(indices)

shuffled = [all_files[i] for i in indices]


# ============================================================
# Copy + rename
# ============================================================

mapping_rows = []

print("\nShuffling and copying...\n")

for new_idx, (label, original_name, original_path) in enumerate(tqdm(shuffled)):

    new_name = f"slab_{new_idx:03d}.npz"
    new_path = os.path.join(shuffle_folder, new_name)

    shutil.copy2(original_path, new_path)

    mapping_rows.append({
        "blind_name": new_name,
        "original_name": original_name,
        "original_path": original_path,
        "label": label
    })


# ============================================================
# Save mapping CSV
# ============================================================

df = pd.DataFrame(mapping_rows)

df.to_csv(output_csv, index=False)

print("\nShuffle complete.")
print(f"Blinded spectra saved to: {shuffle_folder}")
print(f"Mapping saved to: {output_csv}")
print(f"Total shuffled: {len(mapping_rows)}")