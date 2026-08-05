import numpy as np
import pandas as pd
import glob
import os
from scipy.signal import find_peaks
from scipy.ndimage import gaussian_filter1d

# ============================================================
# CONFIGURATION
# ============================================================
BACKGROUND_DIR = "/scratch/s4950836/minds_backgrounds/"
OUTPUT_CSV = "so2_feature_windows.csv"

SO2_TEMP = 700
SO2_CD = 1e17
SO2_RADIUS = 0.5
distance_pc = 100

# Feature matching settings
SMOOTH_SIGMA = 1.0
SO2_PROM_FACTOR = 5.0
SO2_REL_FRAC = 0.02
BG_REL_FRAC = 0.03
MIN_PEAK_PROMINENCE = 0.0

# Window size around each SO2 feature
DELTA_LAMBDA = 0.03  # μm on each side (~ large enough to capture line)
MIN_WINDOW_WIDTH = 3

# Peak comparison
BG_SUPPRESSION_FACTOR = 0.6
# background peak is allowed but must be weaker than 60% of SO₂ peak


# ============================================================
# LOAD CONVOLVER + SO2 SPECTRUM
# ============================================================
from modules.mockSpectra.slabModel import SlabModel
from modules.mockSpectra.molecule import Molecule
from modules.mockSpectra.convolver import Convolver

convolver = Convolver(
    "modules/mockSpectra/data/convolver_data/JWST_MIRI_MRS.json",
    wavelength_overlap="minimal",
    resolving_power="mean"
)
convolver.readResolvingModel()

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
so2_flux_s = gaussian_filter1d(so2_flux, SMOOTH_SIGMA)

print("Generated SO₂ spectrum")

# ============================================================
# DETECT SO₂ FEATURES
# ============================================================
def detect_so2_features(wl, flux):
    med = np.median(flux)
    mad = np.median(np.abs(flux - med))
    local_range = np.max(flux) - np.min(flux)
    
    prom_thr = max(
        mad * SO2_PROM_FACTOR,
        SO2_REL_FRAC * local_range,
        1e-12
    )

    # detect emission peaks
    peaks_p, props_p = find_peaks(flux, prominence=prom_thr)
    # detect absorption peaks
    peaks_n, props_n = find_peaks(-flux, prominence=prom_thr)

    features = []

    for p, prom in zip(peaks_p, props_p["prominences"]):
        features.append((wl[p], flux[p], +1, prom))

    for p, prom in zip(peaks_n, props_n["prominences"]):
        features.append((wl[p], flux[p], -1, prom))

    features.sort(key=lambda x: x[0])
    return features

so2_features = detect_so2_features(so2_wl, so2_flux_s)
print(f"Found {len(so2_features)} SO₂ features")

# ============================================================
# MATCH AGAINST BACKGROUND FILES
# ============================================================

bg_files = sorted(glob.glob(os.path.join(BACKGROUND_DIR, "*.npz")))
results = []

for bg_file in bg_files:
    data = np.load(bg_file)
    wl_bg = data["wavelength"]
    flux_bg = data["flux"]

    # smooth background to remove tiny wiggles
    flux_bg_s = gaussian_filter1d(flux_bg, SMOOTH_SIGMA)

    # detect background peaks
    bg_med = np.median(flux_bg_s)
    bg_range = np.max(flux_bg_s) - np.min(flux_bg_s)
    bg_prom_thr = max(BG_REL_FRAC * bg_range, 1e-12)

    bg_p, bg_prop_p = find_peaks(flux_bg_s, prominence=bg_prom_thr)
    bg_n, bg_prop_n = find_peaks(-flux_bg_s, prominence=bg_prom_thr)

    # turn into list of (wl, prominence)
    bg_features = []
    for p, pr in zip(bg_p, bg_prop_p["prominences"]):
        bg_features.append((wl_bg[p], pr))
    for p, pr in zip(bg_n, bg_prop_n["prominences"]):
        bg_features.append((wl_bg[p], pr))

    # ========================================================
    # Evaluate each SO₂ feature
    # ========================================================
    for peak_wl, peak_y, sign, prom in so2_features:

        wmin = peak_wl - DELTA_LAMBDA
        wmax = peak_wl + DELTA_LAMBDA

        # check background interference
        interfering = [
            (w, pr)
            for (w, pr) in bg_features
            if wmin <= w <= wmax and pr > prom * BG_SUPPRESSION_FACTOR
        ]

        if len(interfering) > 0:
            # background dominates → reject
            continue

        # verify window width on bg grid
        mask = (wl_bg >= wmin) & (wl_bg <= wmax)
        if np.sum(mask) < MIN_WINDOW_WIDTH:
            continue

        results.append({
            "background_file": os.path.basename(bg_file),
            "feature_center": peak_wl,
            "window_start": wmin,
            "window_end": wmax,
            "so2_prominence": prom,
            "so2_sign": sign,
            "n_bg_points": int(np.sum(mask))
        })

# ============================================================
# SAVE RESULTS
# ============================================================
df = pd.DataFrame(results)
df.to_csv(OUTPUT_CSV, index=False)
print("Saved feature windows to:", OUTPUT_CSV)
print(df.head())
