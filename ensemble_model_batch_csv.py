#!/usr/bin/env python3
import os
import ast
import glob
import joblib
import numpy as np
import pandas as pd

# ============================================================
# Utils
# ============================================================
def parse_list(x):
    if isinstance(x, list):
        return x

    if isinstance(x, float) and np.isnan(x):
        return []

    if isinstance(x, str):
        try:
            if x.startswith("array("):
                x = x[len("array("):-1]

            x = x.replace("np.float64(", "").replace(")", "")

            return ast.literal_eval(x)

        except Exception:
            return []

    return []

def safe_log10(x, floor=1e-30):
    return np.log10(max(x, floor))

# ============================================================
# Threshold logic
# ============================================================
thresh_low  = 0.50   # Non-detection
thresh_high = 0.55   # Detection

def interpret(p):
    if p < thresh_low:
        return "Non-detection"
    elif p > thresh_high:
        return "Detection"
    else:
        return "Maybe"

# ============================================================
# Feature construction
# ============================================================
def build_features(row, n_windows):

    feats = []

    for w in range(n_windows):

        conf_raw = row["so2_temp_perwin_conf"][w]

        if conf_raw is not None:

            conf = abs(conf_raw)

            temp_est = row["so2_temp_perwin_est"][w]

            temp_err = (
                row["so2_temp_perwin_err_hi"][w]
                - row["so2_temp_perwin_err_lo"][w]
            )

            dens_est = row["so2_dens_perwin_est"][w]
            dens_lo  = row["so2_dens_perwin_err_lo"][w]
            dens_hi  = row["so2_dens_perwin_err_hi"][w]

            log_dens_est = safe_log10(dens_est)

            log_dens_err = (
                safe_log10(dens_hi) - safe_log10(dens_lo)
                if dens_lo > 0 and dens_hi > dens_lo
                else 0.0
            )

            feats.extend([
                conf,
                temp_est,
                temp_err,
                log_dens_est,
                log_dens_err,
            ])

        else:

            feats.extend([
                0,
                0,
                0,
                0,
                0,
            ])

    return np.asarray(feats, dtype=float)

# ============================================================
# CONFIG
# ============================================================
base_dir = "/scratch/s4950836/so2_injection_csvs_multicomponent/scenario_detection_results_xgbc_multicomponent" # oxygen
# base_dir = "/scratch/s4950836/so2_injection_csvs5/scenario_detection_results_xgbc"  # simplified
# base_dir = "/scratch/s4950836/so2_injection_csvs_multicomponent_allspecies_v2/scenario_detection_results_xgbc_multicomponent_allspecies" # Combined


input_folder = "minds_dataset/feature_vectors"
output_csv = "minds_dataset/all_conclusions_oxygen.csv"

roc_threshold = 0.8
fusion_mode = "weighted_mean"   # ["mean", "weighted_mean", "max"]

# ============================================================
# Load detectability summary
# ============================================================
print("Loading detectability summary...")

summary = pd.read_csv(
    os.path.join(base_dir, "scenario_detectability_summary.csv")
)

good_scenarios = summary[
    summary["roc_auc"] > roc_threshold
].copy()

print("\nUsing ensemble detectors:")
print(good_scenarios[["scenario_idx", "roc_auc"]])

# ============================================================
# Load models
# ============================================================
print("\nLoading ensemble models...")

models = []
weights = []

for _, r in good_scenarios.iterrows():

    scen = int(r["scenario_idx"])
    roc  = r["roc_auc"]

    model_path = os.path.join(
        base_dir,
        f"scenario_{scen}",
        "logistic_model.joblib"
    )

    if not os.path.exists(model_path):
        print(f"[WARNING] Missing model: {model_path}")
        continue

    try:
        model = joblib.load(model_path)

        models.append(model)
        weights.append(roc)

        print(f"Loaded scenario {scen}")

    except Exception as e:
        print(f"[WARNING] Failed loading scenario {scen}: {e}")

if len(models) == 0:
    raise RuntimeError("No ensemble models loaded")

weights = np.array(weights)
weights = weights / weights.sum()

print(f"\nLoaded {len(models)} ensemble detectors")

# ============================================================
# Ensemble prediction
# ============================================================
def ensemble_predict_proba(X):

    probs = []

    for m in models:
        p = m.predict_proba(X)[:,1]
        probs.append(p)

    P = np.vstack(probs)

    if fusion_mode == "mean":
        return P.mean(axis=0)

    elif fusion_mode == "weighted_mean":
        return np.sum(P * weights[:,None], axis=0)

    elif fusion_mode == "max":
        return P.max(axis=0)

    else:
        raise ValueError("Invalid fusion_mode")

# ============================================================
# Find input CSVs
# ============================================================
input_files = sorted(
    glob.glob(os.path.join(input_folder, "*_ccout.csv"))
)

if len(input_files) == 0:
    raise RuntimeError(
        f"No *_ccout.csv files found in: {input_folder}"
    )

print(f"\nFound {len(input_files)} input CSV files")

# ============================================================
# Process all files
# ============================================================
all_rows = []

for idx, input_csv in enumerate(input_files, start=1):

    print("\n" + "=" * 80)
    print(f"[{idx}/{len(input_files)}] Processing:")
    print(input_csv)

    try:

        # ====================================================
        # Load CSV
        # ====================================================
        df = pd.read_csv(input_csv)

        if len(df) == 0:
            print("[WARNING] Empty CSV, skipping")
            continue

        # ====================================================
        # Parse list columns
        # ====================================================
        list_cols = [
            "so2_temp_perwin_est",
            "so2_temp_perwin_err_lo",
            "so2_temp_perwin_err_hi",
            "so2_temp_perwin_conf",
            "so2_dens_perwin_est",
            "so2_dens_perwin_err_lo",
            "so2_dens_perwin_err_hi",
        ]

        for c in list_cols:
            df[c] = df[c].apply(parse_list)

        # ====================================================
        # Number of windows
        # ====================================================
        n_windows = len(df.iloc[0]["so2_temp_perwin_conf"])

        print(f"Detected {n_windows} windows")

        # ====================================================
        # Build features
        # ====================================================
        X = np.vstack(
            df.apply(
                lambda row: build_features(row, n_windows),
                axis=1
            )
        )

        # ====================================================
        # Predict
        # ====================================================
        P = ensemble_predict_proba(X)

        interpretations = [interpret(p) for p in P]

        # ====================================================
        # Build output rows
        # ====================================================
        for i in range(len(df)):

            source_name = (
                df.iloc[i]["source"]
                if "source" in df.columns
                else os.path.basename(input_csv)
            )

            row = {
                "input_file": os.path.basename(input_csv),
                "name": source_name,
                "ensemble_confidence": float(P[i]),
                "interpretation": interpretations[i]
            }

            all_rows.append(row)

        print(f"Processed {len(df)} spectra")

    except Exception as e:

        print(f"[ERROR] Failed processing file:")
        print(input_csv)
        print(e)

# ============================================================
# Save combined CSV
# ============================================================
print("\n" + "=" * 80)
print("Saving combined output CSV...")

out = pd.DataFrame(all_rows)

if len(out) == 0:
    raise RuntimeError("No valid outputs generated")

out = out.sort_values(
    "ensemble_confidence",
    ascending=False
)

out.to_csv(output_csv, index=False)

print("\nSaved combined ensemble results to:")
print(output_csv)

print(f"\nTotal rows written: {len(out)}")

print("\nTop results:")
print(out.head())