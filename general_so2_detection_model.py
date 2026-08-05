import os, ast
import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import roc_auc_score, accuracy_score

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

def categorize_prediction(p):
    if p < thresh_low:
        return "Non-detection"
    elif p > thresh_high:
        return "Detection"
    else:
        return "Maybe"

# Vectorized version
def categorize_predictions(P):
    cats = np.full(P.shape, "Maybe", dtype=object)
    cats[P < thresh_low] = "Non-detection"
    cats[P > thresh_high] = "Detection"
    return cats

def conditional_accuracy(y_true, y_pred_cats):
    # Only consider "Detection" or "Non-detection"
    mask = (y_pred_cats == "Detection") | (y_pred_cats == "Non-detection")
    if np.sum(mask) == 0:
        return np.nan  # no confident predictions
    y_true_masked = y_true[mask]
    y_pred_masked = (y_pred_cats[mask] == "Detection").astype(int)
    return np.mean(y_true_masked == y_pred_masked)


# ============================================================
# Feature construction
# ============================================================
def build_features(row):
    feats = []

    for w in range(n_windows):
        try:
            conf = abs(row["so2_temp_perwin_conf"][w])
        except:
            feats.extend([
                0,
                0,
                0,
                0,
                0,
            ])
            continue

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

    return np.asarray(feats, dtype=float)


# ============================================================
# CONFIG
# ============================================================
base_dir = "/scratch/s4950836/so2_injection_csvs_multicomponent_allspecies_v2/scenario_detection_results_xgbc_multicomponent_allspecies"
data_folder = "/scratch/s4950836/allspecies_analysis_testset"

roc_threshold = 0.8   # only keep good detectors
fusion_mode = "weighted_mean"  # ["mean", "weighted_mean", "max"]

thresh_low  = 0.15      # below -> Non-detection
thresh_high = 0.24      # above -> Detection
# Between = uncertain

# ============================================================
# Load detectability summary
# ============================================================
summary = pd.read_csv(
    os.path.join(base_dir, "scenario_detectability_summary.csv")
)

good_scenarios = summary[summary["roc_auc"] > roc_threshold].copy()

print("Using detectors from scenarios:")
print(good_scenarios[["scenario_idx", "roc_auc"]])

# ============================================================
# Load models
# ============================================================
models = []
weights = []

for _, r in good_scenarios.iterrows():
    scen = int(r["scenario_idx"])
    roc  = r["roc_auc"]

    model_path = os.path.join(base_dir, f"scenario_{scen}", "logistic_model.joblib")
    if not os.path.exists(model_path):
        continue

    bundle = joblib.load(model_path)

    bundle = joblib.load(model_path)  # this is already the model
    models.append({
        "scenario_idx": scen,
        "model": bundle  # just store the model directly
    })

    weights.append(roc)

weights = np.array(weights)
weights = weights / weights.sum()

print(f"Loaded {len(models)} detectors")

# ============================================================
# Prediction function
# ============================================================
def ensemble_predict_proba(X):
    probs = []

    for m in models:
        p  = m["model"].predict_proba(X)[:,1]  # directly X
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
# Validation on all scenarios
# ============================================================
results = []

scenario_files = sorted(
    f for f in os.listdir(data_folder)
    if f.startswith("so2_scenario_") and f.endswith(".csv")
)

list_cols = [
    "so2_temp_perwin_est",
    "so2_temp_perwin_err_lo",
    "so2_temp_perwin_err_hi",
    "so2_temp_perwin_conf",
    "so2_dens_perwin_est",
    "so2_dens_perwin_err_lo",
    "so2_dens_perwin_err_hi",
]

# Load background
df_bg = pd.read_csv(f"{data_folder}/so2_scenario_0.csv")
for c in list_cols:
    df_bg[c] = df_bg[c].apply(parse_list)

n_windows = len(df_bg.iloc[0]["so2_temp_perwin_conf"])
X_bg = np.vstack(df_bg.apply(lambda row: build_features(row), axis=1))
y_bg = np.zeros(len(X_bg))

# Evaluate per scenario
results = []

import matplotlib.pyplot as plt
plt.figure(figsize=(10,5))
for fname in scenario_files:
    scen = int(fname.split("_")[-1].split(".")[0])

    df_sc = pd.read_csv(os.path.join(data_folder, fname))
    for c in list_cols:
        df_sc[c] = df_sc[c].apply(parse_list)

    X_sc = np.vstack(df_sc.apply(lambda row: build_features(row), axis=1))
    y_sc = np.ones(len(X_sc))

    # Combine background + scenario
    X = np.vstack([X_bg, X_sc])
    y = np.concatenate([y_bg, y_sc])

    # Ensemble prediction
    P = ensemble_predict_proba(X)
    y_pred_cats = categorize_predictions(P)

    plt.hist(P, bins=50, alpha=0.5, label=f"Scenario {scen}")

    # Metrics
    roc = roc_auc_score(y, P)
    acc_cond = conditional_accuracy(y, y_pred_cats)

    temp = df_sc["temp_injected"].iloc[0] if scen != 0 else np.nan
    cd   = df_sc["cd_injected"].iloc[0] if scen != 0 else np.nan

    unique, counts = np.unique(y_pred_cats, return_counts=True)
    print(f"Scenario {scen} (T={temp}, CD={cd:.1e}): {dict(zip(unique, counts))}")

    results.append({
        "scenario_idx": scen,
        "temp_injected": temp,
        "cd_injected": cd,
        "roc_auc": roc,
        "accuracy": acc_cond
    })

plt.xlabel("Predicted probability")
plt.ylabel("Count")
plt.legend()
plt.savefig("conditional_hist.png")

# Save results with same format as before
results_df = pd.DataFrame(results[1:]) # Skip background only row
results_df = results_df.sort_values("scenario_idx")  # optional, keeps order
results_df.to_csv("boundary_ensemble_result.csv", index=False)

print("Saved boundary_ensemble_result.csv")


