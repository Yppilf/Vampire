import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
from matplotlib.pyplot import figure,savefig
import matplotlib.pyplot as plt
from projects.cross_correlation_vampire_v2 import CrossCorrelationVampire
from core.vampire import State
from tqdm import tqdm

ref_folder = "/scratch/s4950836/h2o_reference/"
test_folder = "/scratch/s4950836/h2o_rad_test/"
target_param = "emitting_radius_0"

# Init Vampire
vamp = CrossCorrelationVampire(config={
    "reference_folder": ref_folder,
    "target_parameter": target_param
})
true_vals = []
est_vals = []
err_low = []
err_high = []

for file in tqdm(sorted(os.listdir(test_folder)), desc="Processing test files"):
    if not file.endswith(".npz"):
        continue

    try:
        path = os.path.join(test_folder, file)
        data = np.load(path)
        wl_key = next(k for k in data if "wave" in k)
        flux_key = next(k for k in data if "flux" in k or "intens" in k)

        x = data[wl_key]
        y = data[flux_key]
        true = float(data[target_param])

        # Dummy state to plug into Vampire
        desc = []
        est = []
        err = []
        meta = {}
        state = (x, y.tolist(), desc, est, err, meta)

        new_state = vamp._run_method(state, None)
        est_val = new_state[3][new_state[2].index(target_param)]
        err_bounds = new_state[4][new_state[2].index(target_param)]

        true_vals.append(true)
        est_vals.append(est_val)
        err_low.append(err_bounds[0])
        err_high.append(err_bounds[1])
    except Exception as e:
        print(f"Failed on {file}: {e}")
        print(data.files)

# Convert to arrays
true_vals = np.array(true_vals, dtype=float)
est_vals = np.array(est_vals, dtype=float)
err_low = np.array([np.nan if v is None else v for v in err_low], dtype=float)
err_high = np.array([np.nan if v is None else v for v in err_high], dtype=float)

# Plot
plt.figure(figsize=(8, 6))
mask = ~np.isnan(est_vals) & ~np.isnan(true_vals)
plt.errorbar(true_vals[mask], est_vals[mask],
             yerr=[err_low[mask], err_high[mask]],
             fmt='o', label='Estimates', capsize=3)
plt.plot(true_vals, true_vals, 'k--', label='Ideal')
plt.xlabel(f"True {target_param}")
plt.ylabel(f"Estimated {target_param}")
plt.title(f"Vampire Parameter Estimation: {target_param}")
plt.legend()
plt.tight_layout()
plt.savefig(f"estimation_vs_true_{target_param}.png")


