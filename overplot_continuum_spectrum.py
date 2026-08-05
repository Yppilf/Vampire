#!/usr/bin/env python3

import os
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ============================================================
# Settings
# ============================================================

filename = "WaOph6"

spectrum_pickle = f"/scratch/s4950836/z_FullSample-Thomas/{filename}.p"
window_csv = "window_clusters.csv"

so2_folder = "/scratch/s4950836/so2_reference"
h2o_folder = "/scratch/s4950836/h2o_reference"

so2_temps = [300, 700]
h2o_temps = [300, 700]

out_pdf = (
    f"minds_dataset/overplots/"
    f"{filename}_first_window_rawflux.pdf"
)

extra_padding = 0.4
offset_step = 0.25

# ============================================================
# Utilities
# ============================================================

def normalize(y):
    ymin = np.min(y)
    ymax = np.max(y)

    if ymax - ymin <= 0:
        return np.zeros_like(y)

    return (y - ymin) / (ymax - ymin)

# ============================================================
# Load observed spectrum
# ============================================================

with open(spectrum_pickle, "rb") as f:
    data = pickle.load(f)

print("Available keys:")
print(data.keys())

# ------------------------------------------------------------
# IMPORTANT:
# Replace this with whatever key contains the
# NON-continuum-subtracted spectrum.
# Examples:
# Flux
# OriginalFlux
# FluxDensity
# etc.
# ------------------------------------------------------------

F_obs = np.asarray(data["Flux"])
W_obs = np.asarray(data["Wavelength"])

if "FluxErr" in data:
    E_obs = np.asarray(data["FluxErr"])
else:
    E_obs = np.zeros_like(F_obs)

order = np.argsort(W_obs)

W_obs = W_obs[order]
F_obs = F_obs[order]
E_obs = E_obs[order]

# ============================================================
# Load first window
# ============================================================

dfw = pd.read_csv(window_csv)

first = dfw.iloc[0]

orig_start = float(first["window_start"])
orig_end   = float(first["window_end"])

plot_start = orig_start - extra_padding
plot_end   = orig_end + extra_padding

print(
    f"Plotting first window: "
    f"{orig_start:.4f} - {orig_end:.4f} μm"
)

# ============================================================
# Load slabs
# ============================================================

def load_slabs(folder, temps):

    slabs = {}

    for fn in os.listdir(folder):

        if not fn.endswith(".npz"):
            continue

        d = np.load(os.path.join(folder, fn))

        T = int(d["temperature_0"])

        if T not in temps:
            continue

        slabs[T] = (
            d["wavelength"],
            d["flux"]
        )

    return slabs

so2_slabs = load_slabs(
    so2_folder,
    so2_temps
)

h2o_slabs = load_slabs(
    h2o_folder,
    h2o_temps
)

# ============================================================
# Extract wavelength range
# ============================================================

mask = (
    (W_obs >= plot_start) &
    (W_obs <= plot_end)
)

Ww = W_obs[mask]
Fw = F_obs[mask]
Ew = E_obs[mask]

# ============================================================
# Plot
# ============================================================

fig, ax = plt.subplots(
    figsize=(12, 6)
)

# ------------------------------------------------------------
# Observed spectrum (RAW FLUX)
# ------------------------------------------------------------

ax.plot(
    Ww,
    Fw,
    color="black",
    lw=1.5,
    label="Observed (raw flux)"
)

ax.fill_between(
    Ww,
    Fw - Ew,
    Fw + Ew,
    color="black",
    alpha=0.2
)

# ------------------------------------------------------------
# Detection window
# ------------------------------------------------------------

ax.axvspan(
    orig_start,
    orig_end,
    color="red",
    alpha=0.10,
    label="Detection window"
)

# ------------------------------------------------------------
# Determine placement of templates
# ------------------------------------------------------------

yrange = np.max(Fw) - np.min(Fw)

template_height = 0.15 * yrange

offset = np.min(Fw) - 0.2 * yrange

# ------------------------------------------------------------
# SO2
# ------------------------------------------------------------

for T in sorted(so2_slabs):

    Wm, Fm = so2_slabs[T]

    mm = (
        (Wm >= plot_start) &
        (Wm <= plot_end)
    )

    if mm.sum() < 5:
        continue

    model = normalize(Fm[mm])

    ax.plot(
        Wm[mm],
        offset + template_height * model,
        lw=1.5,
        label=f"SO₂ {T} K"
    )

    offset -= offset_step * yrange

# ------------------------------------------------------------
# H2O
# ------------------------------------------------------------

for T in sorted(h2o_slabs):

    Wm, Fm = h2o_slabs[T]

    mm = (
        (Wm >= plot_start) &
        (Wm <= plot_end)
    )

    if mm.sum() < 5:
        continue

    model = normalize(Fm[mm])

    ax.plot(
        Wm[mm],
        offset + template_height * model,
        "--",
        lw=1.5,
        label=f"H₂O {T} K"
    )

    offset -= offset_step * yrange

# ============================================================
# Formatting
# ============================================================

ax.set_xlim(plot_start, plot_end)

ax.set_xlabel("Wavelength (μm)")
ax.set_ylabel("Flux")

ax.set_title(
    f"{filename}: first detection window\n"
    f"Raw observed spectrum vs. slab templates"
)

ax.grid(alpha=0.3)

ax.legend(
    fontsize=9,
    ncol=2
)

fig.tight_layout()

fig.savefig(
    out_pdf,
    dpi=300
)

plt.show()

print(f"Saved: {out_pdf}")