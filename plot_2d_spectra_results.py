import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import re

# -------------------------
# Load data
# -------------------------
df = pd.read_csv("2d_dataset/results_v3.csv")

# -------------------------
# Parse abundances
# -------------------------
def parse_abundances(name):

    m = re.search(r'(\d+)S(\d+)C(\d+)O', name)

    S = float(m.group(1))
    C = float(m.group(2))
    O = float(m.group(3))

    return S, C, O

df[["S","C","O"]] = df["name"].apply(lambda x: pd.Series(parse_abundances(x)))

# Identify SO2 presence
df["SO2_present"] = ~df["name"].str.contains("noSO2")

# Clean label
df["label"] = (
    df["name"]
    .str.replace("wavelength_flux_","")
    .str.replace(".csv","")
    .str.replace("_noSO2","")
)

# -------------------------
# Create deterministic offsets
# -------------------------
unique_labels = sorted(df["label"].unique())
offset_map = {}

spread = 0.18  # total spread of offsets

for i, lab in enumerate(unique_labels):

    offset_map[lab] = (
        (i / (len(unique_labels)-1) - 0.5) * spread
        if len(unique_labels) > 1 else 0
    )

# -------------------------
# Plot
# -------------------------
fig, ax = plt.subplots(figsize=(9,6))

color_with = "#1f77b4"
color_without = "#d62728"

marker_with = "o"
marker_without = "s"

# -------------------------
# Plot points
# -------------------------
for _, row in df.iterrows():

    base_x = row["O"]

    # chemistry-based offset
    chem_offset = offset_map[row["label"]]

    # SO2 pair separation
    so2_offset = -0.025 if row["SO2_present"] else 0.025

    x = base_x + chem_offset + so2_offset
    y = row["ensemble_confidence"]

    color = color_with if row["SO2_present"] else color_without
    marker = marker_with if row["SO2_present"] else marker_without

    ax.scatter(
        x, y,
        s=90,
        color=color,
        marker=marker,
        edgecolor="black",
        linewidth=0.7,
        zorder=3
    )

    ax.text(
        x,
        y + 0.025,
        row["label"],
        fontsize=8,
        ha="center"
    )

# -------------------------
# Threshold lines
# -------------------------
det_thresh = 0.32
nondet_thresh = 0.12

ax.axhline(det_thresh, linestyle="--", color="black", linewidth=1)
ax.axhline(nondet_thresh, linestyle=":", color="black", linewidth=1)

# Only numeric labels
ax.text(df["O"].max(), det_thresh+0.01, "0.32", va="center", fontsize=9)
ax.text(df["O"].max(), nondet_thresh+0.01, "0.12", va="center", fontsize=9)

# -------------------------
# Labels
# -------------------------
ax.set_xlabel("Oxygen abundance scaling", fontsize=12)
ax.set_ylabel("Ensemble confidence", fontsize=12)

ax.set_title(
    "Classifier Predictions for ProDiMo Disk Chemistry Models",
    fontsize=14
)

# -------------------------
# Legend
# -------------------------
from matplotlib.lines import Line2D

legend_elements = [
    Line2D(
        [0],[0],
        marker=marker_with,
        color='w',
        label="SO$_2$ included",
        markerfacecolor=color_with,
        markeredgecolor="black",
        markersize=9
    ),
    Line2D(
        [0],[0],
        marker=marker_without,
        color='w',
        label="SO$_2$ removed",
        markerfacecolor=color_without,
        markeredgecolor="black",
        markersize=9
    )
]

ax.legend(
    handles=legend_elements,
    loc="upper left",
    bbox_to_anchor=(1.02,1),
    frameon=True
)

# -------------------------
# Grid and limits
# -------------------------
ax.grid(alpha=0.25)

ax.set_ylim(0,1.05)

ax.set_xlim(df["O"].min()-0.3, df["O"].max()+0.4)

plt.tight_layout()

plt.savefig(
    "prodimo_validation_improved_v3.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()