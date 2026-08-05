import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
from matplotlib.pyplot import figure,savefig
from projects.cross_correlation_vampire_v2 import CrossCorrelationVampire
from core.vampire import State

def generate_gaussian(x, mu, sigma, A=1.0):
    return A * np.exp(-0.5 * ((x - mu) / sigma) ** 2)

def make_state(x, y, param_desc, param_est, param_err):
    return (x.tolist(), y.tolist(), param_desc, param_est, param_err, {})

def run_test_case(
    mu,
    sigma,
    x_range=(0, 10),
    x_points=500,
    noise_std=0.0,
    x_shift=0.0,
    scale_y=1.0,
    shift_y=0.0,
    mu_offgrid=False,
    sigma_offgrid=False,
    x_points_override=None
):
    x_len = x_points_override if x_points_override is not None else x_points
    x = np.linspace(*x_range, x_len) + x_shift

    # Override mu/sigma off-grid
    if mu_offgrid:
        mu += (x[1] - x[0]) / 2
    if sigma_offgrid:
        sigma += (x[1] - x[0]) / 2

    y = generate_gaussian(x, mu, sigma)
    y *= scale_y
    y += shift_y
    y += np.random.normal(0, noise_std, size=y.shape)

    desc = ["mu", "sigma"]
    est = [None, None]
    err = [(None, None), (None, None)]

    return make_state(x, y, desc, est, err)

def collect_estimates(test_cases, target_param, vampire_config, x_shift=0.0, x_points_override=None, y_shift=0.0, y_scale=1.0, noise_std=0.0):
    estimates = []
    truths = []

    vampire = CrossCorrelationVampire(vampire_config)

    for mu, sigma in test_cases:
        state = run_test_case(mu, sigma, x_shift=x_shift, x_points_override=x_points_override, shift_y=y_shift, scale_y=y_scale, noise_std=noise_std)
        vampire.config["target_parameter"] = target_param
        result = vampire.run(state)

        idx = result[2].index(target_param)
        est_val = result[3][idx]
        est_err = result[4][idx]

        if est_val is None:
            print(f"Skipping failed estimate for input mu={mu}, sigma={sigma}")
            continue

        estimates.append((est_val, est_err))
        truths.append(mu if target_param == "mu" else sigma)

    est_vals, est_errs = zip(*estimates)
    est_vals = np.array(est_vals)
    lower_err = np.array([e[0] if e[0] is not None and e[0] >= 0 else 0.0 for e in est_errs])
    upper_err = np.array([e[1] if e[1] is not None and e[1] >= 0 else 0.0 for e in est_errs])

    return np.array(truths), est_vals, lower_err, upper_err

def plot_multiple_runs(data_groups, target_param, filename, jitter_amount=0.0):
    fig = figure(figsize=(10, 10))
    frame = fig.add_subplot()

    for i, (label, truths, est_vals, lower_err, upper_err) in enumerate(data_groups):
        # Apply a small x-offset per group for better visual separation
        jitter = (i - len(data_groups) // 2) * jitter_amount
        jittered_truths = truths + jitter

        frame.errorbar(jittered_truths, est_vals, yerr=[lower_err, upper_err], fmt='o', label=label)

    min_val = min(np.min(truths) for _, truths, *_ in data_groups)
    max_val = max(np.max(truths) for _, truths, *_ in data_groups)
    frame.plot([min_val, max_val], [min_val, max_val], '--', label='Ideal')

    frame.set_xlabel(f"True {target_param}", fontsize=18)
    frame.set_ylabel(f"Estimated {target_param}", fontsize=18)
    frame.set_title(f"Cross-correlation estimation of {target_param}", fontsize=20)
    frame.tick_params(axis='both', labelsize=16)
    frame.legend(fontsize=16)
    fig.tight_layout()
    savefig(f"tests/{filename}.pdf")


if __name__ == "__main__":
    reference_folder = "tests/mock_data"
    x_range = (0, 10)
    x_points = 500
    step_size = (x_range[1] - x_range[0]) / (x_points - 1)
    half_step = step_size / 2

    mu_grid = np.linspace(2.0, 8.0, 15)  # 15 steps, matching the reference grid
    sigma_grid = np.linspace(0.5, 2.5, 10)  # 10 steps, matching the reference grid

    test_mu_cases = [(mu, 1.2) for mu in mu_grid]
    test_sigma_cases = [(5.0, sigma) for sigma in sigma_grid]

    mu_spacing = mu_grid[1] - mu_grid[0]
    sigma_spacing = sigma_grid[1] - sigma_grid[0]

    test_mu_offgrid_params = [(mu + 0.5 * mu_spacing, 1.2) for mu in mu_grid]
    test_sigma_offgrid_params = [(5.0, sigma + 0.5 * sigma_spacing) for sigma in sigma_grid]

    # Collect estimates for mu
    mu_on = collect_estimates(test_mu_cases, "mu", {
        "reference_folder": reference_folder,
        "target_parameter": "mu"
    }, x_shift=0.0)

    mu_off = collect_estimates(
        [(mu, 1.2) for mu in np.linspace(2.5, 7.5, 10)],
        "mu",
        {
            "reference_folder": reference_folder,
            "target_parameter": "mu"
        },
        x_shift=half_step
    )

    mu_off_resampled = collect_estimates(
        [(mu, 1.2) for mu in np.linspace(2.5, 7.5, 10)],
        "mu",
        {
            "reference_folder": reference_folder,
            "target_parameter": "mu"
        },
        x_shift=half_step,
        x_points_override=800
    )

    mu_offset = collect_estimates(test_mu_offgrid_params, "mu", {
        "reference_folder": reference_folder,
        "target_parameter": "mu"
    }, x_shift=0.0)

    mu_translate = collect_estimates(test_mu_cases, "mu", {
        "reference_folder": reference_folder,
        "target_parameter": "mu"
    }, y_shift=0.5)

    mu_yscale = collect_estimates(test_mu_cases, "mu", {
        "reference_folder": reference_folder,
        "target_parameter": "mu"
    }, y_scale=0.5)

    mu_noise_half = collect_estimates(test_mu_cases, "mu", {
        "reference_folder": reference_folder,
        "target_parameter": "mu"
    }, noise_std=0.5)

    mu_noise_equal = collect_estimates(test_mu_cases, "mu", {
        "reference_folder": reference_folder,
        "target_parameter": "mu"
    }, noise_std=1.0)

    mu_noise_triple = collect_estimates(test_mu_cases, "mu", {
        "reference_folder": reference_folder,
        "target_parameter": "mu"
    }, noise_std=3.0)

    plot_multiple_runs([
        ("On-grid", *mu_on),
        ("Off-grid", *mu_off),
        ("Off-grid, resampled", *mu_off_resampled),
        ("On-grid, offset", *mu_offset),
        ("On-grid, translate", *mu_translate),
        ("On-grid, y-scaled", *mu_yscale),
        ("On-grid, noise_std=0.5", *mu_noise_half),
        ("On-grid, noise_std=1.0", *mu_noise_equal),
        ("On-grid, noise_std=3.0", *mu_noise_triple),
    ], target_param="mu", filename="mu_estimates")

    # Collect estimates for sigma
    sigma_on = collect_estimates(test_sigma_cases, "sigma", {
        "reference_folder": reference_folder,
        "target_parameter": "sigma"
    }, x_shift=0.0)

    sigma_off = collect_estimates(
        [(5.0, s) for s in np.linspace(0.6, 2.2, 10)],
        "sigma",
        {
            "reference_folder": reference_folder,
            "target_parameter": "sigma"
        },
        x_shift=half_step
    )

    sigma_off_resampled = collect_estimates(
        [(5.0, s) for s in np.linspace(0.6, 2.2, 10)],
        "sigma",
        {
            "reference_folder": reference_folder,
            "target_parameter": "sigma"
        },
        x_shift=half_step,
        x_points_override=800
    )

    sigma_offset = collect_estimates(test_sigma_offgrid_params, "sigma", {
        "reference_folder": reference_folder,
        "target_parameter": "sigma"
    }, x_shift=0.0)

    sigma_translate = collect_estimates(test_sigma_cases, "sigma", {
        "reference_folder": reference_folder,
        "target_parameter": "sigma"
    }, y_shift=0.5)

    sigma_yscale = collect_estimates(test_sigma_cases, "sigma", {
        "reference_folder": reference_folder,
        "target_parameter": "sigma"
    }, y_scale=0.5)

    sigma_noise_half = collect_estimates(test_sigma_cases, "sigma", {
        "reference_folder": reference_folder,
        "target_parameter": "sigma"
    }, noise_std=0.5)

    sigma_noise_equal = collect_estimates(test_sigma_cases, "sigma", {
        "reference_folder": reference_folder,
        "target_parameter": "sigma"
    }, noise_std=1.0)

    sigma_noise_triple = collect_estimates(test_sigma_cases, "sigma", {
        "reference_folder": reference_folder,
        "target_parameter": "sigma"
    }, noise_std=3.0)

    plot_multiple_runs([
        ("On-grid", *sigma_on),
        ("Off-grid", *sigma_off),
        ("Off-grid, resampled", *sigma_off_resampled),
        ("On-grid, offset", *sigma_offset),
        ("On-grid, translate", *sigma_translate),
        ("On-grid, y-scaled", *sigma_yscale),
        ("On-grid, noise_std=0.5", *sigma_noise_half),
        ("On-grid, noise_std=1.0", *sigma_noise_equal),
        ("On-grid, noise_std=3.0", *sigma_noise_triple),
    ], target_param="sigma", filename="sigma_estimates")

