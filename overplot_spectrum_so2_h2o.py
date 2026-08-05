#!/usr/bin/env python3

import os
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ============================================================
# User settings
# ============================================================
filename = "1S1C1O"
# spectrum_pickle = f"/scratch/s4950836/z_FullSample-Thomas/{filename}.p"
spectrum_pickle = None
spectrum_csv    = f"2d_thermochemical_v2/raw_data/wavelength_flux_{filename}.csv"
window_csv      = "window_clusters.csv"

so2_folder = "/scratch/s4950836/so2_reference"
h2o_folder = "/scratch/s4950836/h2o_reference"

# Temperatures only (column density fixed / ignored)
so2_temps = [300, 700]   # K
h2o_temps = [300, 700]   # K

out_pdf = f"2d_thermochemical_v2/overplots/{filename}_overplot.pdf"

min_window_width = 0.3   # microns
offset_step = 0.25       # vertical offset per model

# ============================================================
# Utility: strict normalization
# ============================================================
def normalize_strict(y):
    ymin, ymax = np.min(y), np.max(y)
    if ymax - ymin == 0:
        return np.zeros_like(y)
    yn = (y - ymin) / (ymax - ymin)
    return np.clip(yn, 0.0, 1.0)

# ============================================================
# Load observed spectrum (pickle OR CSV)
# ============================================================
if spectrum_pickle is not None:
    with open(spectrum_pickle, "rb") as f:
        data = pickle.load(f)

    W_obs = np.asarray(data["Wavelength"])
    F_obs = np.asarray(data["CSFlux"])
    E_obs = np.asarray(data.get("FluxErr", np.zeros_like(F_obs)))

elif spectrum_csv is not None:
    df = pd.read_csv(spectrum_csv)

    wav_col  = [c for c in df.columns if "wave" in c.lower()][0]
    flux_col = [c for c in df.columns if "flux" in c.lower() and "err" not in c.lower()][0]

    # Try to find an uncertainty column
    err_candidates = [
        c for c in df.columns
        if ("err" in c.lower()) or ("unc" in c.lower())
    ]

    W_obs = df[wav_col].values
    F_obs = df[flux_col].values

    if len(err_candidates) > 0:
        err_col = err_candidates[0]
        E_obs = df[err_col].values
        print(f"Using uncertainty column: {err_col}")
    else:
        E_obs = np.zeros_like(F_obs)
        print("No uncertainty column found in CSV → assuming zero errors")

else:
    raise ValueError("Provide either spectrum_pickle or spectrum_csv")

order = np.argsort(W_obs)
W_obs, F_obs, E_obs = W_obs[order], F_obs[order], E_obs[order]

# ============================================================
# Load and pad detection windows
# ============================================================
dfw = pd.read_csv(window_csv)
windows = []

for w0, w1 in dfw[["window_start", "window_end"]].values:
    width = w1 - w0
    if width < min_window_width:
        pad = 0.5 * (min_window_width - width)
        w0 -= pad
        w1 += pad
    windows.append((w0, w1))

# ============================================================
# Load reference slabs
# ============================================================
def load_slabs(folder, temps):
    slabs = {}
    for fn in os.listdir(folder):
        if not fn.endswith(".npz"):
            continue
        d = np.load(os.path.join(folder, fn))
        T = int(d["temperature_0"])
        if T in temps:
            slabs[T] = (d["wavelength"], d["flux"])
    return slabs

so2_slabs = load_slabs(so2_folder, so2_temps)
h2o_slabs = load_slabs(h2o_folder, h2o_temps)

if len(so2_slabs) != len(so2_temps):
    raise RuntimeError("Missing SO2 slabs")
if len(h2o_slabs) != len(h2o_temps):
    raise RuntimeError("Missing H2O slabs")

# ============================================================
# Plot
# ============================================================
fig, axes = plt.subplots(len(windows), 1,
                         figsize=(14, 3.0 * len(windows)),
                         sharex=False)

if len(windows) == 1:
    axes = [axes]

for i, ((w0, w1), ax) in enumerate(zip(windows, axes)):

    m_obs = (W_obs >= w0) & (W_obs <= w1)
    if m_obs.sum() < 10:
        continue

    Ww = W_obs[m_obs]
    Fw = normalize_strict(F_obs[m_obs])
    Ew = E_obs[m_obs] / max(np.max(np.abs(F_obs[m_obs])), 1e-12)

    # Observed spectrum
    ax.plot(Ww, Fw, color="black", lw=1.6, label="Observed")
    ax.fill_between(Ww,
                    np.clip(Fw - Ew, 0, 1),
                    np.clip(Fw + Ew, 0, 1),
                    color="black", alpha=0.25)

    offset = -offset_step

    # SO2 models
    for T in sorted(so2_slabs):
        Wm, Fm = so2_slabs[T]
        mm = (Wm >= w0) & (Wm <= w1)
        if mm.sum() < 5:
            continue
        ax.plot(Wm[mm],
                normalize_strict(Fm[mm]) + offset,
                lw=1.4, label=f"SO₂ {T} K")
        offset -= offset_step

    # H2O models
    for T in sorted(h2o_slabs):
        Wm, Fm = h2o_slabs[T]
        mm = (Wm >= w0) & (Wm <= w1)
        if mm.sum() < 5:
            continue
        ax.plot(Wm[mm],
                normalize_strict(Fm[mm]) + offset,
                lw=1.4, ls="--", label=f"H₂O {T} K")
        offset -= offset_step

    # Mark original (unpadded) window
    w0_orig, w1_orig = dfw.iloc[i][["window_start", "window_end"]]
    ax.axvspan(w0_orig, w1_orig, color="red", alpha=0.08)

    ax.set_xlim(w0, w1)
    ax.set_ylim(offset - 0.1, 1.1)
    ax.set_ylabel("Normalized Flux")
    ax.set_title(f"Window {i+1}: padded [{w0:.3f}, {w1:.3f}] μm")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, ncol=2)

axes[-1].set_xlabel("Wavelength (μm)")
fig.suptitle(
    "Shape Comparison: Observed vs SO₂ and H₂O Slabs\n"
    "Independent per-window normalization, uncertainty shown",
    fontsize=14
)

fig.tight_layout(rect=[0, 0, 1, 0.96])
fig.savefig(out_pdf)
plt.show()

print(f"Saved: {out_pdf}")
