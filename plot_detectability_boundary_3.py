#!/usr/bin/env python3

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ============================================================
# CONFIG
# ============================================================
csv_path = "boundary_ensemble_altmodel.csv"
output_dir = "boundary_focussed_result_altmodel"
os.makedirs(output_dir, exist_ok=True)

ROC_MARGINAL = 0.70
ROC_DETECTABLE = 0.80

# ============================================================
# LOAD DATA
# ============================================================
print("=" * 80)
print("Loading detectability dataset")
print("=" * 80)

df = pd.read_csv(csv_path)

df["log_cd"] = np.log10(df["cd_injected"])

# keep slight rounding ONLY for stability, not binning
df["log_cd"] = df["log_cd"].round(6)
df["temp_injected"] = df["temp_injected"].round(6)

df = df.drop_duplicates(subset=["temp_injected", "log_cd"])

print(f"Loaded {len(df)} rows")
print(f"Unique parameter combinations: {len(df)}")

# ============================================================
# SCATTER PLOT BASE
# ============================================================
plt.figure(figsize=(9, 7))

sc = plt.scatter(
    df["log_cd"],
    df["temp_injected"],
    c=df["roc_auc"],
    cmap="inferno",
    vmin=0.5,
    vmax=1.0,
    s=300,
    alpha=0.7,
    edgecolor="none"
)

cbar = plt.colorbar(sc)
cbar.set_label("ROC AUC")

# ============================================================
# BOUNDARY POINT EXTRACTION (SAME LOGIC AS BEFORE)
# ============================================================
def compute_boundary_interp(df, value_col, threshold):

    temps = []
    log_cds = []

    for temp, group in df.groupby("temp_injected"):

        group = group.sort_values("log_cd")

        x = group["log_cd"].values
        y = group[value_col].values

        for i in range(len(y) - 1):

            if y[i] < threshold and y[i + 1] >= threshold:

                x1, x2 = x[i], x[i + 1]
                y1, y2 = y[i], y[i + 1]

                frac = (threshold - y1) / (y2 - y1 + 1e-12)

                logcd_boundary = x1 + frac * (x2 - x1)

                temps.append(temp)
                log_cds.append(logcd_boundary)
                break

    return np.array(temps), np.array(log_cds)

temps_70, logcd_70 = compute_boundary_interp(df, "roc_auc", ROC_MARGINAL)
temps_80, logcd_80 = compute_boundary_interp(df, "roc_auc", ROC_DETECTABLE)

# ============================================================
# SMOOTH FIT (GLOBAL QUADRATIC — STABLE)
# ============================================================
def fit_quadratic(temp, logcd):

    logT = np.log10(temp)

    coeffs = np.polyfit(logT, logcd, 2)

    logT_smooth = np.linspace(logT.min(), logT.max(), 400)
    logcd_smooth = np.polyval(coeffs, logT_smooth)

    T_smooth = 10**logT_smooth

    return T_smooth, logcd_smooth, coeffs


T70, CD70, c70 = fit_quadratic(temps_70, logcd_70)
T80, CD80, c80 = fit_quadratic(temps_80, logcd_80)

# ============================================================
# PLOT SMOOTH BOUNDARIES
# ============================================================
plt.plot(
    CD70,
    T70,
    color="cyan",
    lw=3,
    label=f"ROC = {ROC_MARGINAL:.2f}"
)

plt.plot(
    CD80,
    T80,
    color="red",
    lw=3,
    label=f"ROC = {ROC_DETECTABLE:.2f}"
)

# ============================================================
# OPTIONAL: SHOW RAW BOUNDARY POINTS
# ============================================================
plt.scatter(
    logcd_70,
    temps_70,
    color="cyan",
    s=20,
    alpha=0.5
)

plt.scatter(
    logcd_80,
    temps_80,
    color="red",
    s=20,
    alpha=0.5
)

# ============================================================
# LABELS
# ============================================================
plt.ylabel("Temperature (K)")
plt.xlabel("log10(Column Density)")
plt.gca().invert_yaxis()
plt.title("SO₂ Detectability Boundary (Scatter-Based View)")

plt.legend()
plt.tight_layout()

out_path = os.path.join(output_dir, "detectability_scatter_boundary.png")
plt.savefig(out_path, dpi=300)
plt.close()

print(f"Saved: {out_path}")

# ============================================================
# PRINT MODELS
# ============================================================
print("\nROC 0.70 quadratic fit:")
print(c70)

print("\nROC 0.80 quadratic fit:")
print(c80)