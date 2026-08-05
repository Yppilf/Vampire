import os, ast, joblib
import numpy as np
import pandas as pd

# ============================================================
# CONFIG
# ============================================================

base_dir = "/scratch/s4950836/so2_injection_csvs_multicomponent_allspecies_v2/scenario_detection_results_xgbc_multicomponent_allspecies"
data_folder = "/scratch/s4950836/allspecies_analysis_testset"

roc_threshold = 0.8
fusion_mode = "weighted_mean"

confidence_thresholds = np.arange(0.01, 1.00, 0.01)

N_MC = 1000          # Monte Carlo runs (increase to 500–1000 for publication)
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

OUTPUT_CSV = "ensemble_confidence_calibration_testset.csv"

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
# Feature construction
# ============================================================

def build_features(row, n_windows):
    feats = []
    for w in range(n_windows):
        try:
            conf = abs(row["so2_temp_perwin_conf"][w])
        except:
            feats.extend([0, 0, 0, 0, 0])
            continue

        temp_est = row["so2_temp_perwin_est"][w]
        temp_err = row["so2_temp_perwin_err_hi"][w] - row["so2_temp_perwin_err_lo"][w]

        dens_est = row["so2_dens_perwin_est"][w]
        dens_lo  = row["so2_dens_perwin_err_lo"][w]
        dens_hi  = row["so2_dens_perwin_err_hi"][w]

        log_dens_est = safe_log10(dens_est)
        log_dens_err = (
            safe_log10(dens_hi) - safe_log10(dens_lo)
            if dens_lo > 0 and dens_hi > dens_lo else 0.0
        )

        feats.extend([conf, temp_est, temp_err, log_dens_est, log_dens_err])

    return np.asarray(feats, dtype=float)

# ============================================================
# Load detectability summary
# ============================================================

summary = pd.read_csv(os.path.join(base_dir, "scenario_detectability_summary.csv"))
good_scenarios = summary[summary["roc_auc"] > roc_threshold].copy()

print("\nUsing ensemble detectors:")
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

    model = joblib.load(model_path)
    models.append(model)
    weights.append(roc)

weights = np.array(weights)
weights = weights / weights.sum()

print(f"\nLoaded {len(models)} ensemble detectors")

# ============================================================
# Ensemble predictor
# ============================================================

def ensemble_predict_proba(X):
    probs = []
    for m in models:
        probs.append(m.predict_proba(X)[:,1])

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
# Load data
# ============================================================

list_cols = [
    "so2_temp_perwin_est",
    "so2_temp_perwin_err_lo",
    "so2_temp_perwin_err_hi",
    "so2_temp_perwin_conf",
    "so2_dens_perwin_est",
    "so2_dens_perwin_err_lo",
    "so2_dens_perwin_err_hi",
]

# ---------- Background ----------
df_bg = pd.read_csv(f"{data_folder}/so2_scenario_0.csv")
for c in list_cols:
    df_bg[c] = df_bg[c].apply(parse_list)

n_windows = len(df_bg.iloc[0]["so2_temp_perwin_conf"])

X_bg = np.vstack(df_bg.apply(lambda row: build_features(row, n_windows), axis=1))
y_bg = np.zeros(len(X_bg), dtype=int)

# ---------- Positives ----------
scenario_files = sorted(
    f for f in os.listdir(data_folder)
    if f.startswith("so2_scenario_") and f.endswith(".csv") and f != "so2_scenario_0.csv"
)

X_pos_list = []
for fname in scenario_files:
    df_sc = pd.read_csv(os.path.join(data_folder, fname))
    for c in list_cols:
        df_sc[c] = df_sc[c].apply(parse_list)

    X_sc = np.vstack(df_sc.apply(lambda row: build_features(row, n_windows), axis=1))
    X_pos_list.append(X_sc)

X_pos = np.vstack(X_pos_list)
y_pos = np.ones(len(X_pos), dtype=int)

print("\nRaw dataset:")
print(f"  positives = {len(y_pos)}")
print(f"  negatives = {len(y_bg)}")

# ============================================================
# MONTE CARLO CALIBRATION
# ============================================================

all_results = {thr: [] for thr in confidence_thresholds}

for mc in range(N_MC):

    # ---- balance ----
    N = min(len(X_pos), len(X_bg))
    pos_idx = np.random.choice(len(X_pos), N, replace=False)
    neg_idx = np.random.choice(len(X_bg), N, replace=False)

    X_bal = np.vstack([X_pos[pos_idx], X_bg[neg_idx]])
    y_bal = np.concatenate([np.ones(N,dtype=int), np.zeros(N,dtype=int)])

    N_pos = N
    N_neg = N

    # ---- predict ----
    P = ensemble_predict_proba(X_bal)

    for thr in confidence_thresholds:
        mask_det = P >= thr
        mask_nod = P < thr

        if np.sum(mask_det) == 0:
            continue

        y_det = y_bal[mask_det]
        y_nod = y_bal[mask_nod]

        TP = np.sum(y_det == 1)
        FP = np.sum(y_det == 0)
        FN = np.sum(y_nod == 1)
        TN = np.sum(y_nod == 0)

        # metrics
        precision = TP/(TP+FP) if (TP+FP)>0 else np.nan
        recall = TP/(TP+FN) if (TP+FN)>0 else np.nan
        fpr = FP/(FP+TN) if (FP+TN)>0 else np.nan
        miss = FN/(FN+TP) if (FN+TP)>0 else np.nan
        specificity = TN/(TN+FP) if (TN+FP)>0 else np.nan
        npv = TN/(TN+FN) if (TN+FN)>0 else np.nan
        coverage = np.sum(mask_det)/len(P)

        all_results[thr].append([
            precision, recall, fpr, miss, specificity, npv, coverage,
            TP, FP, TN, FN
        ])

# ============================================================
# AGGREGATION
# ============================================================

rows = []

for thr in confidence_thresholds:
    arr = np.array(all_results[thr])
    if len(arr) == 0:
        continue

    mean = np.nanmean(arr, axis=0)
    std  = np.nanstd(arr, axis=0)
    p5   = np.nanpercentile(arr, 5, axis=0)
    p95  = np.nanpercentile(arr, 95, axis=0)

    rows.append({
        "confidence_threshold": thr,

        # mean
        "precision_mean": mean[0],
        "recall_mean": mean[1],
        "fpr_mean": mean[2],
        "miss_mean": mean[3],
        "specificity_mean": mean[4],
        "npv_mean": mean[5],
        "coverage_mean": mean[6],

        # std
        "precision_std": std[0],
        "recall_std": std[1],
        "fpr_std": std[2],
        "miss_std": std[3],
        "specificity_std": std[4],
        "npv_std": std[5],
        "coverage_std": std[6],

        # CI
        "precision_p5": p5[0],
        "precision_p95": p95[0],
        "recall_p5": p5[1],
        "recall_p95": p95[1],
        "coverage_p5": p5[6],
        "coverage_p95": p95[6],
    })

df = pd.DataFrame(rows)
df.to_csv(OUTPUT_CSV, index=False)

print(f"\nSaved MC calibration to: {OUTPUT_CSV}")
print(f"Monte Carlo runs: {N_MC}")
