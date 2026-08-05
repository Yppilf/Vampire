#!/usr/bin/env python3

import os
import ast
import joblib

import numpy as np
import pandas as pd

from sklearn.metrics import roc_auc_score

# ============================================================
# CONFIG
# ============================================================

summary_csv = "boundary_ensemble_result.csv"

scenario_folder = "/scratch/s4950836/allspecies_analysis_testset"

background_folder = (
    "/scratch/s4950836/multicomponent_minds_allspecies_testset"
)

base_dir = (
    "/scratch/s4950836/"
    "so2_injection_csvs_multicomponent_allspecies_v2/"
    "scenario_detection_results_xgbc_multicomponent_allspecies"
)

output_dir = "species_interference_analysis"

os.makedirs(output_dir, exist_ok=True)

# ============================================================
# DETECTOR SETTINGS
# ============================================================

roc_threshold = 0.8

fusion_mode = "weighted_mean"

thresh_low = 0.15
thresh_high = 0.24

# ============================================================
# ANALYSIS SETTINGS
# ============================================================

N_MC = 500

TEMP_BINS = np.arange(50, 1550, 150)

DENS_BINS = np.arange(12, 22, 0.5)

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

            if x.startswith("array("):
                x = x[len("array("):-1]

            x = x.replace(
                "np.float64(",
                ""
            ).replace(
                ")",
                ""
            )

            return ast.literal_eval(x)

        except Exception:

            return []

    return []

def safe_log10(x, floor=1e-30):

    return np.log10(max(x, floor))

# ============================================================
# REGIME CLASSIFICATION
# ============================================================

def classify_regime(roc):

    if roc < 0.7:
        return "below"

    elif roc < 0.9:
        return "near"

    else:
        return "above"

# ============================================================
# FEATURE CONSTRUCTION
# ============================================================

def build_features(row):

    feats = []

    for w in range(n_windows):

        try:

            conf = abs(
                row["so2_temp_perwin_conf"][w]
            )

        except Exception:

            feats.extend([0,0,0,0,0])

            continue

        temp_est = row["so2_temp_perwin_est"][w]

        temp_err = (
            row["so2_temp_perwin_err_hi"][w]
            -
            row["so2_temp_perwin_err_lo"][w]
        )

        dens_est = row["so2_dens_perwin_est"][w]

        dens_lo = row["so2_dens_perwin_err_lo"][w]

        dens_hi = row["so2_dens_perwin_err_hi"][w]

        log_dens_est = safe_log10(dens_est)

        if dens_lo > 0 and dens_hi > dens_lo:

            log_dens_err = (
                safe_log10(dens_hi)
                -
                safe_log10(dens_lo)
            )

        else:

            log_dens_err = 0.0

        feats.extend([

            conf,
            temp_est,
            temp_err,
            log_dens_est,
            log_dens_err

        ])

    return np.asarray(feats, dtype=float)

# ============================================================
# LOAD ENSEMBLE
# ============================================================

summary_det = pd.read_csv(
    os.path.join(
        base_dir,
        "scenario_detectability_summary.csv"
    )
)

good = summary_det[
    summary_det["roc_auc"] > roc_threshold
]

models = []

weights = []

for _, r in good.iterrows():

    scen = int(r["scenario_idx"])

    path = os.path.join(
        base_dir,
        f"scenario_{scen}",
        "logistic_model.joblib"
    )

    if not os.path.exists(path):
        continue

    model = joblib.load(path)

    models.append(model)

    weights.append(r["roc_auc"])

weights = np.array(weights)

weights /= weights.sum()

print(f"Loaded {len(models)} detectors")

# ============================================================
# ENSEMBLE PREDICTION
# ============================================================

def ensemble_predict(X):

    P = np.vstack([

        m.predict_proba(X)[:,1]

        for m in models

    ])

    if fusion_mode == "mean":

        return P.mean(axis=0)

    elif fusion_mode == "weighted_mean":

        return np.sum(
            P * weights[:,None],
            axis=0
        )

    elif fusion_mode == "max":

        return P.max(axis=0)

    else:

        raise ValueError("Invalid fusion mode")

# ============================================================
# LOAD BACKGROUND
# ============================================================

def load_background(bgfile):

    data = np.load(
        os.path.join(background_folder, bgfile),
        allow_pickle=True
    )

    out = []

    comp_ids = []

    for k in data.keys():

        if k.startswith("molecule_"):

            comp_ids.append(
                int(k.split("_")[1])
            )

    comp_ids = sorted(comp_ids)

    for idx in comp_ids:

        species = data[f"molecule_{idx}"]

        if isinstance(species, bytes):
            species = species.decode()

        out.append({

            "species": str(species),

            "component": idx,

            "temp":
            float(data[f"temperature_{idx}"]),

            "logdens":
            np.log10(
                max(
                    float(data[f"density_{idx}"]),
                    1e-30
                )
            )
        })

    return out

# ============================================================
# LOAD SCENARIO SUMMARY
# ============================================================

summary = pd.read_csv(summary_csv)

summary["regime"] = summary[
    "roc_auc"
].apply(classify_regime)

print(summary["regime"].value_counts())

# ============================================================
# LOAD BACKGROUND-ONLY DATA
# ============================================================

list_cols = [

    "so2_temp_perwin_est",
    "so2_temp_perwin_err_lo",
    "so2_temp_perwin_err_hi",
    "so2_temp_perwin_conf",
    "so2_dens_perwin_est",
    "so2_dens_perwin_err_lo",
    "so2_dens_perwin_err_hi"

]

bg_df = pd.read_csv(
    os.path.join(
        scenario_folder,
        "so2_scenario_0.csv"
    )
)

for c in list_cols:

    bg_df[c] = bg_df[c].apply(parse_list)

n_windows = len(
    bg_df.iloc[0]["so2_temp_perwin_conf"]
)

X_bg = np.vstack(

    bg_df.apply(
        lambda r: build_features(r),
        axis=1
    )

)

# ============================================================
# BUILD MASTER TABLE
# ============================================================

rows = []

for _, scen in summary.iterrows():

    scen_idx = int(scen["scenario_idx"])

    regime = scen["regime"]

    scen_file = os.path.join(

        scenario_folder,

        f"so2_scenario_{scen_idx}.csv"

    )

    if not os.path.exists(scen_file):

        continue

    print(f"Scenario {scen_idx}")

    df = pd.read_csv(scen_file)

    for c in list_cols:

        df[c] = df[c].apply(parse_list)

    X_sc = np.vstack(

        df.apply(
            lambda r: build_features(r),
            axis=1
        )

    )

    # --------------------------------------------------------
    # Predict only positive spectra
    # --------------------------------------------------------

    P = ensemble_predict(X_sc)

    detected = P > thresh_high

    # --------------------------------------------------------
    # Attach backgrounds
    # --------------------------------------------------------

    for i, row in df.iterrows():

        bg = load_background(
            row["background_file"]
        )

        for comp in bg:

            rows.append({

                "scenario_idx": scen_idx,

                "regime": regime,

                "probability":
                float(P[i]),

                "detected":
                int(detected[i]),

                "species":
                comp["species"],

                "component":
                comp["component"],

                "temp":
                comp["temp"],

                "logdens":
                comp["logdens"]
            })

master = pd.DataFrame(rows)

print(master.head())

master.to_csv(

    os.path.join(
        output_dir,
        "master_species_table.csv"
    ),

    index=False
)

# ============================================================
# RESIDUAL MAPS
# ============================================================

for regime in ["below", "near", "above"]:

    reg_df = master[
        master["regime"] == regime
    ]

    global_det = reg_df["detected"].mean()

    print()
    print(regime)
    print("global detection =", global_det)

    for species in sorted(
        reg_df["species"].unique()
    ):

        sdf = reg_df[
            reg_df["species"] == species
        ]

        if len(sdf) < 100:
            continue

        residual_stack = []

        for mc in range(N_MC):

            boot = sdf.sample(
                frac=1,
                replace=True
            )

            total, _, _ = np.histogram2d(

                boot["temp"],
                boot["logdens"],

                bins=[
                    TEMP_BINS,
                    DENS_BINS
                ]
            )

            det, _, _ = np.histogram2d(

                boot[
                    boot["detected"] == 1
                ]["temp"],

                boot[
                    boot["detected"] == 1
                ]["logdens"],

                bins=[
                    TEMP_BINS,
                    DENS_BINS
                ]
            )

            with np.errstate(
                divide="ignore",
                invalid="ignore"
            ):

                frac = det / total

            residual = frac - global_det

            residual_stack.append(residual)

        residual_stack = np.array(
            residual_stack
        )

        out = pd.DataFrame({

            "temp_center":
            np.repeat(
                0.5 * (
                    TEMP_BINS[:-1]
                    +
                    TEMP_BINS[1:]
                ),
                len(DENS_BINS)-1
            ),

            "logdens_center":
            np.tile(
                0.5 * (
                    DENS_BINS[:-1]
                    +
                    DENS_BINS[1:]
                ),
                len(TEMP_BINS)-1
            ),

            "residual_mean":
            np.nanmean(
                residual_stack,
                axis=0
            ).flatten(),

            "residual_std":
            np.nanstd(
                residual_stack,
                axis=0
            ).flatten()

        })

        out.to_csv(

            os.path.join(

                output_dir,

                f"{species}_{regime}_residuals.csv"

            ),

            index=False
        )

        print(f"saved {species} {regime}")

print("Done.")