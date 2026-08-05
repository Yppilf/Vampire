import os
import ast
import shutil
import numpy as np
import pandas as pd
from tqdm import tqdm

# ============================================================
# CONFIG
# ============================================================

reference_root = "/scratch/s4950836/so2_reference"
output_root = "/scratch/s4950836/so2_reference_prewindowed2"

background_root = "/scratch/s4950836/multicomponent_minds_allspecies"

os.makedirs(output_root, exist_ok=True)

# ============================================================
# LOAD WINDOWS
# ============================================================

df_windows = pd.read_csv("window_clusters.csv")

windows = (
    df_windows[["window_start", "window_end"]]
    .values
    .tolist()
)

# ============================================================
# DETERMINE CANONICAL GRIDS
# ============================================================
# We assume:
# - training observations may differ slightly
# - but partitioner windows are fixed
# - we want ONE canonical wavelength grid per window
#
# We derive those from a representative background spectrum.
# ============================================================

sample_bg = sorted([
    f for f in os.listdir(background_root)
    if f.endswith(".npz")
])[0]

sample_path = os.path.join(background_root, sample_bg)

sample = np.load(sample_path)

x_full = np.asarray(sample["wavelength"], dtype=np.float64)

window_grids = {}

print("Building canonical wavelength grids...")

for wmin, wmax in windows:

    mask = (x_full >= wmin) & (x_full <= wmax)

    xw = x_full[mask].copy()

    if len(xw) < 2:
        continue

    key = f"window_{wmin:.2f}_{wmax:.2f}"

    window_grids[key] = {
        "x": xw,
        "wmin": wmin,
        "wmax": wmax
    }

    os.makedirs(
        os.path.join(output_root, key),
        exist_ok=True
    )

print(f"Prepared {len(window_grids)} canonical windows.")

# ============================================================
# PROCESS REFERENCES
# ============================================================

reference_files = sorted([
    f for f in os.listdir(reference_root)
    if f.endswith(".npz")
])

print(f"Processing {len(reference_files)} reference spectra...")

for fname in tqdm(reference_files):

    inpath = os.path.join(reference_root, fname)

    try:
        ref = np.load(inpath, allow_pickle=True)

    except Exception as e:
        print(f"[WARN] Failed loading {fname}: {e}")
        continue

    if "wavelength" not in ref or "flux" not in ref:
        continue

    ref_x = np.asarray(ref["wavelength"], dtype=np.float64)
    ref_flux = np.asarray(ref["flux"], dtype=np.float64)

    # ========================================================
    # COPY METADATA
    # ========================================================

    metadata = {}

    for k in ref.files:

        if k in ["wavelength", "flux"]:
            continue

        metadata[k] = ref[k]

    # ========================================================
    # CREATE PREWINDOWED FILES
    # ========================================================

    for window_name, info in window_grids.items():

        x_target = info["x"]

        wmin = info["wmin"]
        wmax = info["wmax"]

        # --------------------------------------------
        # Restrict source region first
        # --------------------------------------------

        mask = (
            (ref_x >= wmin)
            & (ref_x <= wmax)
        )

        if not np.any(mask):
            continue

        ref_x_slice = ref_x[mask]
        ref_flux_slice = ref_flux[mask]

        if len(ref_flux_slice) < 2:
            continue

        # --------------------------------------------
        # Interpolate ONCE FOREVER
        # --------------------------------------------

        interp_flux = np.interp(
            x_target,
            ref_x_slice,
            ref_flux_slice,
            left=0.0,
            right=0.0
        ).astype(np.float64)

        # --------------------------------------------
        # Save
        # --------------------------------------------

        outpath = os.path.join(
            output_root,
            window_name,
            fname
        )

        save_dict = {
            "wavelength": x_target.astype(np.float64),
            "flux": interp_flux
        }

        save_dict.update(metadata)

        np.savez(
            outpath,
            **save_dict
        )

print("Finished preprocessing references.")