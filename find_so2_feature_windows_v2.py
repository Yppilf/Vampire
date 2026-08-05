import numpy as np
import pandas as pd
import glob
import os


from projects.cross_correlation_vampire import CrossCorrelationVampire
from modules.mockSpectra.slabModel import SlabModel
from modules.mockSpectra.molecule import Molecule
from modules.mockSpectra.convolver import Convolver

# ============================================================
# USER CONFIG
# ============================================================

BACKGROUND_DIR = "/scratch/s4950836/minds_backgrounds/"
OUTPUT_CSV = "so2_positive_residual_windows.csv"

SO2_TEMP = 700
SO2_CD = 1e17
SO2_RADIUS = 0.5   # as in your snippet
RESIDUAL_THRESHOLD = 0.0  # look for strictly positive residuals
MIN_WINDOW_WIDTH = 3      # must be at least 3 consecutive points

distance_pc = 100  # or whatever your standard distance is

convolver = Convolver(
    "modules/mockSpectra/data/convolver_data/JWST_MIRI_MRS.json",
    wavelength_overlap="minimal",
    resolving_power="mean"
)
convolver.readResolvingModel()

# ============================================================
# GENERATE SO2 SLAB
# ============================================================

def generate_so2_spectrum(temp, cd):
    mol = Molecule("SO2")
    slab = SlabModel(
        molecules=[mol],
        convolver=convolver,
        densities=[cd],
        temperatures=[temp],
        emitting_radii=[SO2_RADIUS],
        distance=distance_pc,
        normalize=False
    )
    slab.generate_spectrum(verbose=False)
    return slab.wavelength.copy(), slab.flux.copy()

so2_wl, so2_flux = generate_so2_spectrum(SO2_TEMP, SO2_CD)
print("Generated SO2 slab:", so2_wl.shape, so2_flux.shape)

# ============================================================
# LOAD BACKGROUND FILES
# ============================================================

bg_files = sorted(glob.glob(os.path.join(BACKGROUND_DIR, "*.npz")))
print("Found", len(bg_files), "background files.")

results = []

# ============================================================
# PROCESS EACH BACKGROUND
# ============================================================

for bg_file in bg_files:
    data = np.load(bg_file)
    wl_bg = data["wavelength"]
    flux_bg = data["flux"]

    # Interpolate SO2 to background grid (if different)
    flux_so2_interp = np.interp(wl_bg, so2_wl, so2_flux)

    # Residual
    resid = flux_so2_interp - flux_bg

    # ========================================================
    # FIND WINDOWS WHERE resid > 0
    # ========================================================
    positive = resid > RESIDUAL_THRESHOLD

    # Find contiguous True regions
    indices = np.where(positive)[0]

    if len(indices) == 0:
        print(f"No positive residual windows in {bg_file}")
        continue

    # Split into chunks of consecutive indices
    chunks = np.split(indices, np.where(np.diff(indices) != 1)[0] + 1)

    for ch in chunks:
        if len(ch) < MIN_WINDOW_WIDTH:
            continue  # ignore tiny noise-sized peaks

        start_wl = wl_bg[ch[0]]
        end_wl = wl_bg[ch[-1]]

        results.append({
            "background_file": os.path.basename(bg_file),
            "so2_temp": SO2_TEMP,
            "so2_cd": SO2_CD,
            "window_start": float(start_wl),
            "window_end": float(end_wl),
            "n_points": len(ch),
            "residual_peak": float(np.max(resid[ch]))
        })

# ============================================================
# SAVE RESULTS
# ============================================================

df = pd.DataFrame(results)
df.to_csv(OUTPUT_CSV, index=False)
print("Saved windows to:", OUTPUT_CSV)
print(df.head())
