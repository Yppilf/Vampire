import os
import ast
import joblib
import numpy as np
import pandas as pd

# ============================================================
# CONFIG
# ============================================================

base_dir = "/scratch/s4950836/so2_injection_csvs5/scenario_detection_results_xgbc"
data_folder = "/scratch/s4950836/so2_injection_csvs_proper"
background_folder = "/scratch/s4950836/minds_backgrounds_testing"

roc_threshold = 0.6
fusion_mode = "weighted_mean"
CONFIDENCE_THRESHOLD = 0.2

# Monte Carlo
N_MC = 500
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

# binning
TEMP_BINS = np.arange(50, 1550, 200)
DENS_BINS = np.logspace(12, 21, 5)

OUTPUT_DIR = "background_species_detection_maps_mc_proper"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================================
# UTILS
# ============================================================

def parse_list(x):
    if isinstance(x, list):
        return x
    if isinstance(x, float) and np.isnan(x):
        return []
    if isinstance(x, str):
        try:
            x = x.replace("np.float64(", "").replace(")", "")
            return ast.literal_eval(x)
        except Exception:
            return []
    return []

def safe_log10(x, floor=1e-30):
    return np.log10(max(x, floor))

# ============================================================
# FEATURE CONSTRUCTION
# ============================================================

def build_features(row, n_windows):
    feats = []
    for w in range(n_windows):
        feats.extend([
            abs(row["so2_temp_perwin_conf"][w]),
            row["so2_temp_perwin_est"][w],
            row["so2_temp_perwin_err_hi"][w] - row["so2_temp_perwin_err_lo"][w],
            safe_log10(row["so2_dens_perwin_est"][w]),
            safe_log10(row["so2_dens_perwin_err_hi"][w]) -
            safe_log10(row["so2_dens_perwin_err_lo"][w])
            if row["so2_dens_perwin_err_lo"][w] > 0 else 0.0
        ])
    return np.asarray(feats, dtype=float)

# ============================================================
# BACKGROUND LOADER
# ============================================================

def get_background_species(bg_file):
    data = np.load(os.path.join(background_folder, bg_file))
    temps = np.array([data[f"temperature_{i}"] for i in range(6)])
    dens  = np.array([data[f"density_{i}"] for i in range(6)])
    return temps, dens

# ============================================================
# LOAD ENSEMBLE
# ============================================================

summary = pd.read_csv(os.path.join(base_dir, "scenario_detectability_summary.csv"))
good = summary[summary["roc_auc"] > roc_threshold]

models, weights = [], []
for _, r in good.iterrows():
    p = os.path.join(base_dir, f"scenario_{int(r.scenario_idx)}", "logistic_model.joblib")
    if os.path.exists(p):
        models.append(joblib.load(p))
        weights.append(r.roc_auc)

weights = np.array(weights)
weights /= weights.sum()

def ensemble_predict(X):
    P = np.vstack([m.predict_proba(X)[:,1] for m in models])
    return np.sum(P * weights[:,None], axis=0)

print(f"Loaded {len(models)} ensemble models")

# ============================================================
# LOAD POSITIVE DATA
# ============================================================

list_cols = [
    "so2_temp_perwin_est", "so2_temp_perwin_err_lo",
    "so2_temp_perwin_err_hi", "so2_temp_perwin_conf",
    "so2_dens_perwin_est", "so2_dens_perwin_err_lo",
    "so2_dens_perwin_err_hi"
]

X_all = []
bg_all = []

scenario_files = sorted(
    f for f in os.listdir(data_folder)
    if f.startswith("so2_scenario_") and f.endswith(".csv")
    and f != "so2_scenario_0.csv"
)

for fname in scenario_files:
    df = pd.read_csv(os.path.join(data_folder, fname))
    for c in list_cols:
        df[c] = df[c].apply(parse_list)

    n_windows = len(df.iloc[0]["so2_temp_perwin_conf"])
    X_all.append(np.vstack(df.apply(lambda r: build_features(r, n_windows), axis=1)))

    for bg in df["background_file"]:
        bg_all.append(get_background_species(bg))

X_all = np.vstack(X_all)
bg_all = np.array(bg_all, dtype=object)

N = len(X_all)
print(f"Injected positives: {N}")

# ============================================================
# PREDICT ONCE
# ============================================================

P_all = ensemble_predict(X_all)
det_all = P_all >= CONFIDENCE_THRESHOLD

# ============================================================
# MONTE CARLO PER-SPECIES MAPS
# ============================================================
for s in range(6):
    temps = np.unique([bg_all[i][0][s] for i in range(N)])
    dens  = np.unique([bg_all[i][1][s] for i in range(N)])
    print(f"Species {s}:")
    print("  unique temps:", len(temps), temps[:10])
    print("  unique dens :", len(dens), dens[:10])

for s in range(6):

    temp = np.array([bg_all[i][0][s] for i in range(N)])
    dens = np.array([bg_all[i][1][s] for i in range(N)])

    frac_stack = []
    tot_stack  = []
    det_stack  = []

    for mc in range(N_MC):
        idx = np.random.choice(N, N, replace=True)

        t = temp[idx]
        d = dens[idx]
        det = det_all[idx]

        tot, _, _ = np.histogram2d(t, d, bins=[TEMP_BINS, DENS_BINS])
        hit, _, _ = np.histogram2d(t[det], d[det], bins=[TEMP_BINS, DENS_BINS])

        with np.errstate(divide="ignore", invalid="ignore"):
            frac = hit / tot

        frac_stack.append(frac)
        tot_stack.append(tot)
        det_stack.append(hit)

    frac_stack = np.array(frac_stack)

    out = {
        "temp_bin_center": np.repeat(0.5*(TEMP_BINS[:-1]+TEMP_BINS[1:]), len(DENS_BINS)-1),
        "dens_bin_center": np.tile(0.5*(DENS_BINS[:-1]+DENS_BINS[1:]), len(TEMP_BINS)-1),
        "det_frac_mean": np.nanmean(frac_stack, axis=0).flatten(),
        "det_frac_std": np.nanstd(frac_stack, axis=0).flatten(),
        "det_frac_p5": np.nanpercentile(frac_stack, 5, axis=0).flatten(),
        "det_frac_p95": np.nanpercentile(frac_stack, 95, axis=0).flatten(),
        "N_total_mean": np.mean(tot_stack, axis=0).flatten(),
        "N_detected_mean": np.mean(det_stack, axis=0).flatten(),
    }

    df_out = pd.DataFrame(out)
    df_out.to_csv(
        os.path.join(OUTPUT_DIR, f"species_{s}_detection_fraction_mc.csv"),
        index=False
    )

    print(f"Saved MC detection map for species {s}")

print("Done.")
