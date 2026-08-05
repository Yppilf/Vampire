#!/usr/bin/env python3
import os
import pandas as pd
import numpy as np

# =========================
# PATHS
# =========================
blind_folder = "/scratch/s4950836/blind_test_spectra_multicomponent/blind_shuffle"
mapping_csv  = os.path.join(blind_folder, "blind_mapping.csv")

positive_csv = "/scratch/s4950836/blind_test_spectra_multicomponent/positives/positive_injections.csv"

model_csv  = "blind_overplots_multicomponent/npz_batch_conclusion.csv"
manual_csv = "blind_overplots_multicomponent/blind_estimates.csv"

output_csv = "blind_overplots_multicomponent/blind_master_results_multicomponent.csv"


# =========================
# NORMALIZATION FUNCTION
# =========================
def normalize_slab_name(name):
    """
    Convert ANY slab-like string into canonical form: slab_<int>
    Handles:
        slab_072.npz → slab_72
        slab_72      → slab_72
        slab_72.npz  → slab_72
        blind072     → slab_72
    """
    if pd.isna(name):
        return None

    name = str(name)

    # Remove extension
    name = name.replace(".npz", "")

    # Convert blind → slab
    name = name.replace("blind", "slab_")

    # Extract integer
    try:
        num = int(name.split("_")[-1])
        return f"slab_{num}"
    except:
        return None


# =========================
# LOAD TABLES
# =========================
df_map    = pd.read_csv(mapping_csv)
df_pos    = pd.read_csv(positive_csv)
df_model  = pd.read_csv(model_csv)
df_manual = pd.read_csv(manual_csv)

# Strip whitespace everywhere
for df_ in [df_map, df_pos, df_model, df_manual]:
    df_.columns = df_.columns.str.strip()


# =========================
# STANDARDIZE NAMES
# =========================

# Mapping
df_map["blind_name"] = df_map["blind_name"].apply(normalize_slab_name)
df_map["original_name_clean"] = df_map["original_name"].apply(normalize_slab_name)

# Model
if "name" in df_model.columns:
    df_model = df_model.rename(columns={"name": "blind_name"})
df_model["blind_name"] = df_model["blind_name"].apply(normalize_slab_name)

# Manual
df_manual["blind_name"] = df_manual["blind_id"].apply(normalize_slab_name)

# Injection table
df_pos["background_clean"] = df_pos["background_file"].apply(normalize_slab_name)


# =========================
# VALIDATION (CRUCIAL)
# =========================
def check_keys(label, keys):
    missing = keys.isna().sum()
    if missing > 0:
        raise ValueError(f"{label}: {missing} invalid slab names after normalization")

check_keys("df_map.blind_name", df_map["blind_name"])
check_keys("df_model.blind_name", df_model["blind_name"])
check_keys("df_manual.blind_name", df_manual["blind_name"])
check_keys("df_pos.background_clean", df_pos["background_clean"])


# =========================
# TRUE LABEL
# =========================
df_map["true_binary"] = (df_map["label"] == "positive").astype(int)


# =========================
# ATTACH INJECTION VALUES
# =========================
df_map = df_map.merge(
    df_pos[["background_clean", "so2_cd", "so2_temp"]],
    left_on="original_name_clean",
    right_on="background_clean",
    how="left"
)

# Enforce physics truth
mask_neg = df_map["true_binary"] == 0
df_map.loc[mask_neg, "so2_cd"] = 0.0
df_map.loc[mask_neg, "so2_temp"] = np.nan

mask_pos = df_map["true_binary"] == 1

if df_map.loc[mask_pos, "so2_cd"].isna().any():
    missing = df_map.loc[mask_pos & df_map["so2_cd"].isna(), "blind_name"]
    raise ValueError(f"Missing CD for positives:\n{missing.tolist()}")

if df_map.loc[mask_pos, "so2_temp"].isna().any():
    missing = df_map.loc[mask_pos & df_map["so2_temp"].isna(), "blind_name"]
    raise ValueError(f"Missing TEMP for positives:\n{missing.tolist()}")


# =========================
# MERGE MODEL RESULTS
# =========================
df = df_map.merge(
    df_model[["blind_name", "ensemble_confidence", "interpretation"]],
    on="blind_name",
    how="left"
)

# Debug check
missing_model = df["ensemble_confidence"].isna().sum()
print(f"[INFO] Missing model results: {missing_model}/{len(df)}")

# Model binary
df["model_binary"] = (df["interpretation"] == "Detection").astype(int)


# =========================
# MERGE HUMAN RESULTS
# =========================
df = df.merge(
    df_manual[["blind_name", "decision"]],
    on="blind_name",
    how="left"
)

missing_manual = df["decision"].isna().sum()
print(f"[INFO] Missing human results: {missing_manual}/{len(df)}")

# Human binary
df["human_binary"] = (df["decision"] == "YES").astype(int)


# =========================
# ADD FILE PATH
# =========================
df["spectrum_file"] = df["blind_name"].apply(
    lambda x: os.path.join(blind_folder, x + ".npz")
)


# =========================
# FINAL OUTPUT
# =========================
final_cols = [
    "blind_name",
    "spectrum_file",
    "true_binary",
    "so2_cd",
    "so2_temp",
    "model_binary",
    "ensemble_confidence",
    "human_binary",
    "decision",
    "interpretation",
]

df_final = df[final_cols].sort_values("blind_name")

df_final.to_csv(output_csv, index=False)

print(f"\nMaster CSV saved to:\n{output_csv}")