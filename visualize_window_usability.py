import os
import ast
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ============================================================
# CONFIG
# ============================================================

merged_csv = "window_clusters.csv"

root_folder = "/scratch/s4950836/minds_backgrounds"
target_reference_file = "/scratch/s4950836/so2_reference/slab_261.npz"

species_order = ["H2O", "CO2", "CH4", "NH3", "CO", "OH"]  # consistent vertical order


# ============================================================
# Load SO2 reference spectrum
# ============================================================
def load_background(path):
    data = np.load(path, allow_pickle=True)
    x = np.asarray(data["wavelength"], float)
    y = np.asarray(data["flux"], float)
    return x, y

xtarget, ytarget = load_background(target_reference_file)


# ============================================================
# Load merged windows table
# ============================================================
df = pd.read_csv(merged_csv)

# Parse lists and dicts from string literals
df["slabs_present"] = df["slabs_present"].apply(ast.literal_eval)
df["species_present"] = df["species_present"].apply(ast.literal_eval)
df["species_stats"] = df["species_stats"].apply(ast.literal_eval)


# ============================================================
# Prepare Figure
# ============================================================
n_rows = len(df)

fig, axes = plt.subplots(
    n_rows, 3,
    figsize=(17, 3.2 * n_rows),
    gridspec_kw={
        "width_ratios": [2.0, 2.2, 2.2],   # SO2 panel, temperature panel, density panel
        "hspace": 0.55,
    }
)

if n_rows == 1:
    axes = np.array([axes])


# ============================================================
# Plotting Loop
# ============================================================
for r, row in df.iterrows():

    wmin = row["window_start"]
    wmax = row["window_end"]

    # Extract SO2 window
    mask_tg = (xtarget >= wmin) & (xtarget <= wmax)
    xt, yt = xtarget[mask_tg], ytarget[mask_tg]

    # If SO2 grid is weirdly aligned
    if len(xt) < 2:
        xt, yt = np.array([wmin, wmax]), np.array([0, 0])

    # Left panel = SO2-only spectrum
    ax_so2 = axes[r, 0]
    ax_so2.plot(xt, yt, color="black", lw=1.8)
    ax_so2.set_ylabel(f"{wmin:.3f} – {wmax:.3f} µm")
    ax_so2.set_title("SO₂ Reference Window", fontsize=12)
    ax_so2.grid(alpha=0.25)
    if r == n_rows - 1:
        ax_so2.set_xlabel("Wavelength (µm)")

    # Middle panel = Background temperature stats
    ax_temp = axes[r, 1]
    ax_temp.set_title("Background Temperature Ranges", fontsize=12)
    ax_temp.grid(alpha=0.3)

    # Right panel = Background density stats
    ax_dens = axes[r, 2]
    ax_dens.set_title("Background Density Ranges", fontsize=12)
    ax_dens.grid(alpha=0.3)

    # Extract species stats (dict)
    sstats = row["species_stats"]

    # For vertical alignment use numeric index
    for i, sp in enumerate(species_order[::-1]):  # top = H2O
        if sp not in sstats:
            continue

        stats = sstats[sp]

        tmin = stats["min_temp"]
        tmax = stats["max_temp"]
        dmin = stats["min_density"]
        dmax = stats["max_density"]

        y_pos = i

        # Temperature interval bar
        ax_temp.plot([tmin, tmax], [y_pos, y_pos], lw=4, label=sp)

        # Density interval bar (log axis ideal)
        ax_dens.plot([dmin, dmax], [y_pos, y_pos], lw=4, label=sp)

    # Y-axis labels for the species
    y_ticks = list(range(len(species_order)))
    axes[r, 1].set_yticks(y_ticks)
    axes[r, 1].set_yticklabels(species_order[::-1])
    axes[r, 2].set_yticks(y_ticks)
    axes[r, 2].set_yticklabels(species_order[::-1])

    # Density on log scale (recommended)
    axes[r, 2].set_xscale("log")

    if r == n_rows - 1:
        axes[r, 1].set_xlabel("Temperature (K)")
        axes[r, 2].set_xlabel("Density (cm⁻³ or unit)")


fig.tight_layout()
outfile = "window_usability_diagnostic.png"
plt.savefig(outfile, dpi=200)
print(f"Saved {outfile}")
