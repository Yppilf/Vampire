import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks

# ============================================================
# CONFIG
# ============================================================

REFERENCE_FOLDER = "/scratch/s4950836/so2_reference"

# ------------------------------------------------------------
# Detectability boundary
# ------------------------------------------------------------

a = 5.0278
b = -28.6787
c = 56.0604

# ------------------------------------------------------------
# Distance thresholds
# ------------------------------------------------------------
# We ONLY care about spectra close to the boundary.

ABOVE_MIN = 0.0
ABOVE_MAX = 0.3

BELOW_MIN = -0.3
BELOW_MAX = 0.0

# ------------------------------------------------------------
# Temperature bins
# ------------------------------------------------------------

TEMP_BINS = [
    (0, 300),
    (300, 600),
    (600, 2000)
]

# ------------------------------------------------------------
# Peak detection
# ------------------------------------------------------------

PEAK_PROMINENCE = 0.05
TOP_N_PEAKS = 15

# ============================================================
# DETECTABILITY BOUNDARY
# ============================================================

def boundary_logcd(logT):
    return a * logT**2 + b * logT + c

# ============================================================
# NORMALIZATION
# ============================================================

def normalize_flux(flux):
    """
    Normalize spectrum morphology rather than amplitude.

    This is CRITICAL because we care about:
    - feature emergence
    - not total brightness
    """

    max_flux = np.max(np.abs(flux))

    if max_flux == 0:
        return flux

    return flux / max_flux

# ============================================================
# LOAD SPECTRA
# ============================================================

spectra = []

print("Loading SO2 reference spectra...\n")

for file in sorted(os.listdir(REFERENCE_FOLDER)):

    if not file.endswith(".npz"):
        continue

    path = os.path.join(REFERENCE_FOLDER, file)

    try:

        data = np.load(path)

        # ----------------------------------------------------
        # Adjust if your keys differ
        # ----------------------------------------------------

        wavelength = data["wavelength"]
        flux = data["flux"]

        T = float(data["temperature_0"])
        CD = float(data["density_0"])

        logT = np.log10(T)
        logCD = np.log10(CD)

        boundary = boundary_logcd(logT)

        # Positive = detectable side
        distance = logCD - boundary

        spectra.append({
            "file": file,
            "wavelength": wavelength,
            "flux": normalize_flux(flux),
            "T": T,
            "CD": CD,
            "distance": distance
        })

    except Exception as e:

        print(f"FAILED: {file}")
        print(e)

print(f"\nLoaded {len(spectra)} spectra")

# ============================================================
# MAIN ANALYSIS LOOP
# ============================================================

for Tmin, Tmax in TEMP_BINS:

    print("\n================================================")
    print(f"TEMPERATURE BIN: {Tmin} - {Tmax} K")
    print("================================================")

    # --------------------------------------------------------
    # Select spectra in temperature bin
    # --------------------------------------------------------

    temp_specs = [
        s for s in spectra
        if Tmin <= s["T"] < Tmax
    ]

    # --------------------------------------------------------
    # Split around boundary
    # --------------------------------------------------------

    above_specs = [
        s for s in temp_specs
        if ABOVE_MIN <= s["distance"] <= ABOVE_MAX
    ]

    below_specs = [
        s for s in temp_specs
        if BELOW_MIN <= s["distance"] <= BELOW_MAX
    ]

    print(f"Above boundary: {len(above_specs)}")
    print(f"Below boundary: {len(below_specs)}")

    # Skip empty bins
    if len(above_specs) == 0 or len(below_specs) == 0:

        print("Skipping: insufficient spectra")
        continue

    # --------------------------------------------------------
    # Stack spectra
    # --------------------------------------------------------

    wave = above_specs[0]["wavelength"]

    above_flux = np.array([
        s["flux"] for s in above_specs
    ])

    below_flux = np.array([
        s["flux"] for s in below_specs
    ])

    # --------------------------------------------------------
    # Compute means
    # --------------------------------------------------------

    mean_above = np.mean(above_flux, axis=0)
    mean_below = np.mean(below_flux, axis=0)

    # --------------------------------------------------------
    # Emergence spectrum
    # --------------------------------------------------------
    #
    # Positive peaks:
    # lines/features that APPEAR
    # when crossing the detectability boundary.
    #
    # This is the key quantity.
    # --------------------------------------------------------

    emergence = mean_above - mean_below

    # --------------------------------------------------------
    # Persistence analysis
    # --------------------------------------------------------
    #
    # Measure how often a feature exists
    # rather than only its mean amplitude.
    #
    # This is MUCH more robust.
    # --------------------------------------------------------

    threshold = 0.1

    above_presence = np.mean(
        above_flux > threshold,
        axis=0
    )

    below_presence = np.mean(
        below_flux > threshold,
        axis=0
    )

    persistence_diff = above_presence - below_presence

    # --------------------------------------------------------
    # Peak finding
    # --------------------------------------------------------

    peaks, properties = find_peaks(
        persistence_diff,
        prominence=PEAK_PROMINENCE
    )

    prominences = properties["prominences"]

    # Sort strongest peaks
    sort_idx = np.argsort(prominences)[::-1]

    peaks = peaks[sort_idx]
    prominences = prominences[sort_idx]

    # --------------------------------------------------------
    # Report strongest candidate wavelengths
    # --------------------------------------------------------

    print("\nTop candidate emergence features:")

    for i in range(min(TOP_N_PEAKS, len(peaks))):

        idx = peaks[i]

        print(
            f"{i+1:2d} | "
            f"lambda = {wave[idx]:.4f} | "
            f"persistence = {persistence_diff[idx]:.3f} | "
            f"prominence = {prominences[i]:.3f}"
        )

    # ========================================================
    # PLOT: MEAN NORMALIZED SPECTRA
    # ========================================================

    plt.figure(figsize=(15, 6))

    plt.plot(
        wave,
        mean_above,
        label="Just ABOVE boundary"
    )

    plt.plot(
        wave,
        mean_below,
        label="Just BELOW boundary"
    )

    plt.xlabel("Wavelength")
    plt.ylabel("Normalized Flux")

    plt.title(
        f"SO$_2$ Boundary Spectra "
        f"({Tmin}-{Tmax} K)"
    )

    plt.legend()
    plt.grid(alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        f"boundary_mean_{Tmin}_{Tmax}.png",
        dpi=300
    )

    plt.close()

    # ========================================================
    # PLOT: EMERGENCE SPECTRUM
    # ========================================================

    plt.figure(figsize=(15, 6))

    plt.plot(
        wave,
        emergence
    )

    # Mark peaks
    plt.scatter(
        wave[peaks[:TOP_N_PEAKS]],
        emergence[peaks[:TOP_N_PEAKS]],
        s=40
    )

    for i in range(min(TOP_N_PEAKS, len(peaks))):

        idx = peaks[i]

        plt.annotate(
            f"{wave[idx]:.2f}",
            (
                wave[idx],
                emergence[idx]
            ),
            textcoords="offset points",
            xytext=(0, 8),
            fontsize=7
        )

    plt.xlabel("Wavelength")
    plt.ylabel("Emergence Strength")

    plt.title(
        f"Feature Emergence Across Boundary "
        f"({Tmin}-{Tmax} K)"
    )

    plt.grid(alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        f"boundary_emergence_{Tmin}_{Tmax}.png",
        dpi=300
    )

    plt.close()

    # ========================================================
    # PLOT: PERSISTENCE DIFFERENCE
    # ========================================================

    plt.figure(figsize=(15, 6))

    plt.plot(
        wave,
        persistence_diff
    )

    # Mark strongest persistence peaks
    plt.scatter(
        wave[peaks[:TOP_N_PEAKS]],
        persistence_diff[peaks[:TOP_N_PEAKS]],
        s=40
    )

    for i in range(min(TOP_N_PEAKS, len(peaks))):

        idx = peaks[i]

        plt.annotate(
            f"{wave[idx]:.2f}",
            (
                wave[idx],
                persistence_diff[idx]
            ),
            textcoords="offset points",
            xytext=(0, 8),
            fontsize=7
        )

    plt.xlabel("Wavelength")
    plt.ylabel("Persistence Difference")

    plt.title(
        f"Boundary-Persistent SO$_2$ Features "
        f"({Tmin}-{Tmax} K)"
    )

    plt.grid(alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        f"boundary_persistence_{Tmin}_{Tmax}.png",
        dpi=300
    )

    plt.close()

print("\nDone.")