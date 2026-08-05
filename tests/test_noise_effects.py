import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
from matplotlib.pyplot import figure,savefig
import matplotlib.pyplot as plt
from projects.cross_correlation_vampire_v2 import CrossCorrelationVampire
from core.vampire import State
from tqdm import tqdm

ref_folder = "/scratch/s4950836/h2o_reference2/"
test_folder = "/scratch/s4950836/h2o_dens_test/"
target_param = "emitting_radius"

# SNR values to test
snr_values = [0.1, 0.5, 1, 2, 3, 4, 5, 6]

# Init Vampire
vamp = CrossCorrelationVampire(config={
    "reference_folder": ref_folder,
    "target_parameter": target_param
})
plt.figure(figsize=(8, 6))

# Loop over SNR values
for snr in snr_values:
    true_vals = []
    est_vals = []
    err_low = []
    err_high = []

    for file in tqdm(sorted(os.listdir(test_folder)), desc=f"SNR={snr}"):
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

            # Add Gaussian noise according to SNR
            # Define signal strength as mean absolute flux (you may want rms instead)
            signal_level = np.max(y) - np.min(y)
            noise_std = signal_level / snr
            noise = np.random.normal(0, noise_std, size=y.shape)
            y_noisy = y + noise

            print(f"SNR={snr}: signal={signal_level:.3e}, noise_std={noise_std:.3e}, "
                f"flux range=({y.min():.3e}, {y.max():.3e}), noisy range=({y_noisy.min():.3e}, {y_noisy.max():.3e})")


            # Run through Vampire
            state = (x, y_noisy.tolist(), [], [], [], {})
            new_state = vamp._run_method(state, None)

            est_val = new_state[3][new_state[2].index(target_param)]
            err_bounds = new_state[4][new_state[2].index(target_param)]

            true_vals.append(true)
            est_vals.append(est_val)
            err_low.append(err_bounds[0])
            err_high.append(err_bounds[1])
            print(true,est_val)
        except Exception as e:
            print(f"Failed on {file}: {e}")
            print(data.files)

    # Convert to arrays
    true_vals = np.array(true_vals, dtype=float)
    est_vals = np.array(est_vals, dtype=float)
    err_low = np.array([np.nan if v is None else v for v in err_low], dtype=float)
    err_high = np.array([np.nan if v is None else v for v in err_high], dtype=float)

    # Plot this SNR as one curve
    mask = ~np.isnan(est_vals) & ~np.isnan(true_vals)
    plt.errorbar(true_vals[mask], est_vals[mask],
                 yerr=[err_low[mask], err_high[mask]],
                 fmt='o', capsize=3, alpha=0.7, label=f"SNR={snr}")

# Plot reference line
plt.plot(true_vals, true_vals, 'k--', label='Ideal')

# Labels and save
plt.xlabel(f"True {target_param}")
plt.ylabel(f"Estimated {target_param}")
plt.title(f"Vampire Parameter Estimation with Noise: {target_param}")
plt.legend()
plt.xscale('log')
plt.yscale('log')
plt.tight_layout()
plt.savefig(f"estimation_vs_true_{target_param}_snr_sweep.png")


