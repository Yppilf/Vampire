#!/usr/bin/env python3

import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks

# ============================================================
# CONFIG
# ============================================================

from modules.mockSpectra.slabModel import SlabModel
from modules.mockSpectra.molecule import Molecule
from modules.mockSpectra.convolver import Convolver

# ------------------------------------------------------------
# Boundary model (ROC=0.8 fit or your chosen final one)
# ------------------------------------------------------------
a = 5.0277714
b = -28.67865497
c = 56.06044368

def boundary_logcd(logT):
    return a * logT**2 + b * logT + c


# ------------------------------------------------------------
# Sampling design (CRITICAL PART)
# ------------------------------------------------------------

T_min, T_max = 100, 900
N_T = 12

# offsets in log10(CD) around boundary
OFFSETS = np.array([-0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75])

# temperature bins for analysis
TEMP_BINS = [
    (100, 300),
    (300, 600),
    (600, 900)
]

# persistence / peak detection
THRESHOLD = 0.1
PEAK_PROMINENCE = 0.05
TOP_N = 15


# ------------------------------------------------------------
# Fixed physical parameters
# ------------------------------------------------------------
EMITTING_RADIUS = 1.0
DISTANCE_PC = 100


# ============================================================
# MODEL SETUP
# ============================================================

convolver = Convolver(
    "modules/mockSpectra/data/convolver_data/JWST_MIRI_MRS.json",
    wavelength_overlap="minimal",
    resolving_power="mean"
)
convolver.readResolvingModel()


# ============================================================
# NORMALIZATION
# ============================================================

def normalize_flux(flux):
    maxv = np.max(np.abs(flux))
    return flux / maxv if maxv > 0 else flux


# ============================================================
# SLAB GENERATION
# ============================================================

def generate_slab(T, CD):
    so2 = Molecule("SO2")

    slab = SlabModel(
        molecules=[so2],
        convolver=convolver,
        densities=[CD],
        temperatures=[T],
        emitting_radii=[EMITTING_RADIUS],
        distance=DISTANCE_PC,
        normalize=False
    )

    slab.generate_spectrum(verbose=False)

    return slab.wavelength.copy(), slab.flux.copy()


# ============================================================
# BUILD BOUNDARY SAMPLED DATASET
# ============================================================

print("Generating boundary-focused SO2 slabs...")

logT_vals = np.linspace(np.log10(T_min), np.log10(T_max), N_T)

dataset = []

for logT in logT_vals:

    T = 10**logT
    base_logCD = boundary_logcd(logT)

    for off in OFFSETS:

        logCD = base_logCD + off
        CD = 10**logCD

        try:
            wave, flux = generate_slab(T, CD)

            dataset.append({
                "T": T,
                "CD": CD,
                "logT": logT,
                "logCD": logCD,
                "offset": off,
                "wave": wave,
                "flux": normalize_flux(flux)
            })

        except Exception as e:
            print(f"Failed T={T:.0f}, CD={CD:.2e}: {e}")

print(f"Generated {len(dataset)} slabs")


# ============================================================
# ANALYSIS LOOP
# ============================================================

for Tmin, Tmax in TEMP_BINS:

    print("\n==============================================")
    print(f"TEMPERATURE BIN: {Tmin}-{Tmax} K")
    print("==============================================")

    subset = [
        s for s in dataset
        if Tmin <= s["T"] < Tmax
    ]

    above = [
        s for s in subset
        if 0.0 <= s["offset"] <= 1.0
    ]

    below = [
        s for s in subset
        if -1.0 <= s["offset"] < 0.0
    ]

    if len(above) == 0 or len(below) == 0:
        print("Skipping (insufficient slabs)")
        continue

    wave = above[0]["wave"]

    above_flux = np.array([s["flux"] for s in above])
    below_flux = np.array([s["flux"] for s in below])

    # --------------------------------------------------------
    # MEAN SPECTRA
    # --------------------------------------------------------
    mean_above = np.mean(above_flux, axis=0)
    mean_below = np.mean(below_flux, axis=0)

    emergence = mean_above - mean_below


    # --------------------------------------------------------
    # PERSISTENCE (feature stability)
    # --------------------------------------------------------
    above_presence = np.mean(above_flux > THRESHOLD, axis=0)
    below_presence = np.mean(below_flux > THRESHOLD, axis=0)

    persistence = above_presence - below_presence


    # --------------------------------------------------------
    # PEAK DETECTION
    # --------------------------------------------------------
    peaks, props = find_peaks(persistence, prominence=PEAK_PROMINENCE)

    if len(peaks) > 0:
        order = np.argsort(props["prominences"])[::-1]
        peaks = peaks[order]


    # ========================================================
    # PRINT FEATURES
    # ========================================================
    print("\nTop emerging SO2 features:")

    for i in range(min(TOP_N, len(peaks))):
        idx = peaks[i]
        print(
            f"{i+1:2d} | λ={wave[idx]:.4f} | "
            f"persist={persistence[idx]:.3f} | "
            f"emergence={emergence[idx]:.3f}"
        )


    # ========================================================
    # PLOT 1: MEAN SPECTRA
    # ========================================================
    plt.figure(figsize=(14,5))
    plt.plot(wave, mean_above, label="Above boundary")
    plt.plot(wave, mean_below, label="Below boundary")
    plt.title(f"Mean SO2 spectra ({Tmin}-{Tmax}K)")
    plt.xlabel("Wavelength")
    plt.ylabel("Normalized flux")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"slab_mean_{Tmin}_{Tmax}.png", dpi=300)
    plt.close()


    # ========================================================
    # PLOT 2: EMERGENCE
    # ========================================================
    plt.figure(figsize=(14,5))
    plt.plot(wave, emergence)
    plt.scatter(wave[peaks[:TOP_N]], emergence[peaks[:TOP_N]])

    for i in range(min(TOP_N, len(peaks))):
        idx = peaks[i]
        plt.annotate(
            f"{wave[idx]:.2f}",
            (wave[idx], emergence[idx]),
            textcoords="offset points",
            xytext=(0,8),
            fontsize=7
        )

    plt.title(f"SO2 emergence across boundary ({Tmin}-{Tmax}K)")
    plt.xlabel("Wavelength")
    plt.ylabel("Emergence")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"slab_emergence_{Tmin}_{Tmax}.png", dpi=300)
    plt.close()


    # ========================================================
    # PLOT 3: PERSISTENCE
    # ========================================================
    plt.figure(figsize=(14,5))
    plt.plot(wave, persistence)
    plt.scatter(wave[peaks[:TOP_N]], persistence[peaks[:TOP_N]])

    for i in range(min(TOP_N, len(peaks))):
        idx = peaks[i]
        plt.annotate(
            f"{wave[idx]:.2f}",
            (wave[idx], persistence[idx]),
            textcoords="offset points",
            xytext=(0,8),
            fontsize=7
        )

    plt.title(f"SO2 persistence across boundary ({Tmin}-{Tmax}K)")
    plt.xlabel("Wavelength")
    plt.ylabel("Persistence difference")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"slab_persistence_{Tmin}_{Tmax}.png", dpi=300)
    plt.close()


print("\nDone.")