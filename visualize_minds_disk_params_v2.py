import pandas as pd
import seaborn as sns
import numpy as np
import matplotlib.pyplot as plt

# ----------------------------
# File paths
# ----------------------------
merged_csv = "minds_stellar_with_inclinations.csv"
confidence_simple_csv = "minds_dataset/all_conclusions_simple.csv"
confidence_oxygen_csv = "minds_dataset/all_conclusions_oxygen.csv"

# ----------------------------
# Load CSVs
# ----------------------------
df_stellar = pd.read_csv(merged_csv)
df_simple = pd.read_csv(confidence_simple_csv)
df_oxygen = pd.read_csv(confidence_oxygen_csv)

# ----------------------------
# Clean disk names for merging
# ----------------------------
def clean_name(name):
    return str(name).replace(" ", "").replace("*","").replace("+","") \
                    .replace("-","").replace(":","").replace(".","").upper()

df_stellar['Disk_clean'] = df_stellar['Disk'].apply(clean_name)
df_simple['Disk_clean'] = df_simple['name'].apply(clean_name)
df_oxygen['Disk_clean'] = df_oxygen['name'].apply(clean_name)

# ----------------------------
# Merge confidences into stellar table
# ----------------------------
df = df_stellar.merge(
    df_simple[['Disk_clean','ensemble_confidence']],
    on='Disk_clean',
    how='left'
).rename(columns={'ensemble_confidence': 'Simple'})

df = df.merge(
    df_oxygen[['Disk_clean','ensemble_confidence']],
    on='Disk_clean',
    how='left'
).rename(columns={'ensemble_confidence': 'Oxygen'})

# ----------------------------
# Ensure numeric columns
# ----------------------------
numeric_cols = [
    'Lstar_Lsun', 'Mstar_Msun', 'Age_Myr',
    'Inclination_deg', 'Inclination_deg_err',
    'Distance_pc', 'Teff_K', 'Simple', 'Oxygen'
]

for col in numeric_cols:
    if col not in df.columns:
        df[col] = np.nan
    df[col] = pd.to_numeric(df[col], errors='coerce')

# ----------------------------
# Plot setup
# ----------------------------
sns.set(style="whitegrid")
fig, axes = plt.subplots(2, 3, figsize=(18, 10))
axes = axes.flatten()

params = [
    'Lstar_Lsun', 'Mstar_Msun', 'Age_Myr',
    'Inclination_deg', 'Distance_pc', 'Teff_K'
]

styles = {
    "Simple": dict(color="blue", marker="o"),
    "Oxygen": dict(color="darkorange", marker="s")
}

# ----------------------------
# Plot setup
# ----------------------------
sns.set(style="whitegrid")

fig, axes = plt.subplots(2, 3, figsize=(20, 11), sharey=True)
axes = axes.flatten()

params = [
    'Lstar_Lsun', 'Mstar_Msun', 'Age_Myr',
    'Inclination_deg', 'Distance_pc', 'Teff_K'
]

styles = {
    "Simple": dict(color="blue", marker="o"),
    "Oxygen": dict(color="darkorange", marker="s")
}

# ----------------------------
# FIRST PASS: determine global y-range
# ----------------------------
all_y = []

for model in ["Simple", "Oxygen"]:
    if model in df.columns:
        all_y.append(df[model].values)

all_y = np.concatenate([y[~np.isnan(y)] for y in all_y if y is not None])

y_min = np.nanmin(all_y)
y_max = np.nanmax(all_y)

# small padding so points don't touch frame
pad = 0.05 * (y_max - y_min)
y_limits = (y_min - pad, y_max + pad)

# ----------------------------
# Plotting
# ----------------------------
for i, (ax, param) in enumerate(zip(axes.flat, params)):

    for model in ["Simple", "Oxygen"]:
        x = df[param]
        y = df[model]

        mask = x.notnull() & y.notnull()
        x_valid = x[mask]
        y_valid = y[mask]

        ax.scatter(
            x_valid,
            y_valid,
            s=70,
            alpha=0.75,
            edgecolor='k',
            label=model if i == 0 else None,
            **styles[model]
        )

        if len(x_valid) > 1:
            m, b = np.polyfit(x_valid, y_valid, 1)
            x_fit = np.linspace(x_valid.min(), x_valid.max(), 100)
            y_fit = m * x_fit + b

            ax.plot(
                x_fit,
                y_fit,
                linestyle="--",
                linewidth=2,
                color=styles[model]["color"]
            )

    ax.set_xlabel(param, fontsize=20)

    col = i % 3
    if col == 0:
        ax.set_ylabel("Detection Confidence", fontsize=20)
    else:
        ax.set_ylabel("")

    ax.set_ylim(y_limits)
    ax.tick_params(axis='both', labelsize=12)

# ----------------------------
# Title + legend
# ----------------------------
handles, labels = axes[0].get_legend_handles_labels()

fig.legend(
    handles,
    labels,
    ncol=2,
    fontsize=20,
)

fig.suptitle(
    "Detection Confidence vs Stellar and Disk Parameters (Simple vs Oxygen model)",
    fontsize=20,
    y=1.02
)

# spacing fix so title doesn't clip
# plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.tight_layout()
plt.savefig("minds_disk_params_two_models.pdf", dpi=300, bbox_inches="tight")
plt.show()