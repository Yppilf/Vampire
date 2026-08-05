import os
import numpy as np
import pandas as pd
from scipy.stats import pearsonr

# ============================================================
# SETTINGS
# ============================================================

h2o_folder = "/scratch/s4950836/h2o_reference"
oh_folder  = "/scratch/s4950836/oh_reference"
so2_folder = "/scratch/s4950836/so2_reference"

window_csv = "window_clusters.csv"

max_components = 10
n_mc = 10

rng = np.random.default_rng(42)

# ============================================================
# HELPERS
# ============================================================

def normalize(x):
    x = np.asarray(x, float)

    if np.max(x) == np.min(x):
        return np.zeros_like(x)

    return (x - np.min(x)) / (np.max(x) - np.min(x))


def interp(Ws, Fs, Wt):
    return np.interp(Wt, Ws, Fs, left=0, right=0)

# ============================================================
# WINDOWS
# ============================================================

dfw = pd.read_csv(window_csv)

windows = dfw[
    ["window_start", "window_end"]
].values

# ============================================================
# LOAD REFERENCE GRID
# ============================================================

def load_species(folder):

    out = {}

    for fn in os.listdir(folder):

        if not fn.endswith(".npz"):
            continue

        d = np.load(os.path.join(folder, fn))

        T = int(d["temperature_0"])

        W = d["wavelength"]
        F = normalize(d["flux"])

        out[T] = (W, F)

    return out


h2o = load_species(h2o_folder)
oh   = load_species(oh_folder)

temps_h2o = sorted(h2o.keys())
temps_oh  = sorted(oh.keys())

# ============================================================
# LOAD SO2
# ============================================================

so2_refs = []

for fn in os.listdir(so2_folder):

    if not fn.endswith(".npz"):
        continue

    d = np.load(os.path.join(so2_folder, fn))

    T = int(d["temperature_0"])

    W = d["wavelength"]
    F = normalize(d["flux"])

    so2_refs.append((T, W, F))

Wref = h2o[temps_h2o[0]][0]

# ============================================================
# RANDOM MIXTURE
# ============================================================

def random_mixture(species_dict, available_temps, N):

    chosen = rng.choice(
        available_temps,
        size=N,
        replace=False
    )

    weights = rng.random(N)
    weights /= weights.sum()

    mix = np.zeros_like(Wref)

    for T, w in zip(chosen, weights):

        W, F = species_dict[T]

        mix += w * interp(W, F, Wref)

    return normalize(mix), chosen, weights

# ============================================================
# ANALYSIS
# ============================================================

def analyse_species(species_name,
                    species_dict,
                    temps):

    rows = []

    for window_idx, (w0, w1) in enumerate(windows):

        mask = (Wref >= w0) & (Wref <= w1)

        if mask.sum() < 10:
            continue

        print(
            f"{species_name} "
            f"window {window_idx+1}/{len(windows)}"
        )

        for N in range(1, max_components + 1):

            for mc in range(n_mc):

                mix, chosen, weights = random_mixture(
                    species_dict,
                    temps,
                    N
                )

                y = mix[mask]

                best_corr = -1
                best_so2T = np.nan

                for Tso2, Wso2, Fso2 in so2_refs:

                    ref = interp(
                        Wso2,
                        Fso2,
                        Wref
                    )[mask]

                    try:
                        r, _ = pearsonr(
                            y,
                            ref
                        )
                    except:
                        r = np.nan

                    if np.isnan(r):
                        continue

                    if r > best_corr:
                        best_corr = r
                        best_so2T = Tso2

                rows.append({

                    "species": species_name,

                    "window": window_idx,

                    "window_start": w0,
                    "window_end": w1,

                    "N_components": N,
                    "mc": mc,

                    "correlation": best_corr,

                    "best_so2_temperature":
                        best_so2T,

                    "selected_temperatures":
                        ";".join(
                            map(str, chosen)
                        ),

                    "weights":
                        ";".join(
                            f"{x:.6f}"
                            for x in weights
                        )

                })

    return pd.DataFrame(rows)

# ============================================================
# RUN
# ============================================================

df_h2o = analyse_species(
    "H2O",
    h2o,
    temps_h2o
)

df_oh = analyse_species(
    "OH",
    oh,
    temps_oh
)

df = pd.concat(
    [df_h2o, df_oh],
    ignore_index=True
)

# ============================================================
# SAVE
# ============================================================

df.to_csv(
    "oxygen_complexity_mc_results.csv",
    index=False
)

print(df.head())
print()
print("Saved oxygen_complexity_mc_results.csv")