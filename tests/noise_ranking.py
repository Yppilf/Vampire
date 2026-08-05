#!/usr/bin/env python3
import os, sys
import numpy as np
import json
from tqdm import tqdm
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from projects.cross_correlation_vampire_v2 import CrossCorrelationVampire
from concurrent.futures import ProcessPoolExecutor, as_completed

# -----------------------
# User config
# -----------------------
snr_values = [0.1, 0.5, 1, 2, 3, 4, 5, 6]
n_realizations = 5   # noise draws per file/SNR
tol_T = 20        # K tolerance for temperature
tol_logN = 0.2       # dex tolerance for log10(column density) => within 1 order of magnitude

# species_cfg: species -> (ref_folder, temp_test_folder, dens_test_folder)
species_cfg = {
    "H2O": ("/scratch/s4950836/h2o_reference/", "/scratch/s4950836/h2o_temp_test/", "/scratch/s4950836/h2o_dens_test/"),
    "CO2": ("/scratch/s4950836/co2_reference/", "/scratch/s4950836/co2_temp_test/", "/scratch/s4950836/co2_dens_test/"),
    "CH4": ("/scratch/s4950836/ch4_reference/", "/scratch/s4950836/ch4_temp_test/", "/scratch/s4950836/ch4_dens_test/"),
    "NH3": ("/scratch/s4950836/nh3_reference/", "/scratch/s4950836/nh3_temp_test/", "/scratch/s4950836/nh3_dens_test/"),
    "CO": ("/scratch/s4950836/co_reference/", "/scratch/s4950836/co_temp_test/", "/scratch/s4950836/co_dens_test/"),
    "SO2": ("/scratch/s4950836/so2_reference/", "/scratch/s4950836/so2_temp_test/", "/scratch/s4950836/so2_dens_test/"),
    "HCN": ("/scratch/s4950836/hcn_reference/", "/scratch/s4950836/hcn_temp_test/", "/scratch/s4950836/hcn_dens_test/"),
    "C2H2": ("/scratch/s4950836/c2h2_reference/", "/scratch/s4950836/c2h2_temp_test/", "/scratch/s4950836/c2h2_dens_test/"),
    "OH": ("/scratch/s4950836/oh_reference/", "/scratch/s4950836/oh_temp_test/", "/scratch/s4950836/oh_dens_test/"),
    "H2S": ("/scratch/s4950836/h2s_reference/", "/scratch/s4950836/h2s_temp_test/", "/scratch/s4950836/h2s_dens_test/"),
}

# -----------------------
# Helpers
# -----------------------
def add_noise_rms(y, snr, rng):
    sig_rms = np.std(y)
    if snr <= 0:
        return y + rng.normal(0.0, 1.0, size=y.shape) * 1e6
    noise_std = sig_rms / snr
    return y + rng.normal(0.0, noise_std, size=y.shape)

def load_xy_truth(npz_path, wanted_keys=("temperature_0","density_0")):
    d = np.load(npz_path)
    wl_key = next((k for k in d.files if "wave" in k), None)
    flux_key = next((k for k in d.files if "flux" in k or "intens" in k), None)
    if wl_key is None or flux_key is None:
        raise ValueError(f"No wavelength/flux keys in {npz_path}, keys={d.files}")
    x = d[wl_key]; y = d[flux_key]
    truth = {}
    for k in wanted_keys:
        if k in d:
            truth[k] = float(d[k])
    return x, y, truth

def safe_log10_arr(a):
    a = np.asarray(a, float)
    with np.errstate(divide='ignore'):
        return np.log10(np.where(a>0, a, np.nan))

# Compute metrics for a **single parameter** using test files in test_folder
def run_single_param(ref_folder, test_folder, target_param, snr_values, n_realizations, tol, rng):
    vamp = CrossCorrelationVampire(config={
        "reference_folder": ref_folder,
        "target_parameter": target_param
    })

    per_snr_true = {s: [] for s in snr_values}
    per_snr_est  = {s: [] for s in snr_values}

    files = sorted([f for f in os.listdir(test_folder) if f.endswith(".npz")])
    for fname in tqdm(files, desc=f"tests:{os.path.basename(test_folder)}:{target_param}"):
        path = os.path.join(test_folder, fname)
        x, y, truth = load_xy_truth(path, wanted_keys=(target_param,))
        if target_param not in truth:
            continue
        true_val = truth[target_param]

        for snr in snr_values:
            for _ in range(n_realizations):
                y_noisy = add_noise_rms(y, snr, rng)
                state = (x, y_noisy.tolist(), [], [], [], {})
                new_state = vamp._run_method(state, None)
                desc = new_state[2]; ests = new_state[3]
                try:
                    est_val = ests[desc.index(target_param)]
                except Exception:
                    est_val = np.nan
                per_snr_true[snr].append(true_val)
                per_snr_est[snr].append(est_val)

    # calculate metrics
    metrics = {}
    for snr in snr_values:
        tv = np.asarray(per_snr_true[snr], float)
        ev = np.asarray(per_snr_est[snr], float)
        ok = np.isfinite(tv) & np.isfinite(ev)
        if ok.sum() == 0:
            metrics[snr] = dict(n=0, rmse=np.nan, bias=np.nan, frac_within=np.nan)
            continue
        tv = tv[ok]; ev = ev[ok]
        rmse = float(np.sqrt(np.mean((ev - tv)**2)))
        bias = float(np.mean(ev - tv))
        # frac_within: for densities we assume input should be in log space externally
        frac_within = float(np.mean(np.abs(ev - tv) <= tol))
        metrics[snr] = dict(n=int(tv.size), rmse=rmse, bias=bias, frac_within=frac_within)
    return metrics

def snr_at_target_fraction(metrics, target=0.8):
    snrs = np.array(sorted(metrics.keys()), float)
    frac = np.array([metrics[s]["frac_within"] for s in snrs], float)
    ok = np.isfinite(frac)
    if ok.sum() < 2:
        return np.nan
    xs = np.log10(snrs[ok]); ys = frac[ok]
    if ys[0] >= target:
        return snrs[ok][0]
    for i in range(len(xs)-1):
        if ys[i] < target <= ys[i+1]:
            t = (target - ys[i]) / (ys[i+1] - ys[i])
            log_snr = xs[i] + t * (xs[i+1] - xs[i])
            return 10**log_snr
    return np.nan

def auc_fraction_vs_logsnr(metrics):
    snrs = np.array(sorted(metrics.keys()), float)
    frac = np.array([metrics[s]["frac_within"] for s in snrs], float)
    ok = np.isfinite(frac)
    if ok.sum() < 2:
        return np.nan
    x = np.log10(snrs[ok]); y = frac[ok]
    area = np.trapz(y, x)
    return float(area / (x[-1] - x[0]))

# Evaluate one species: uses separate test folders for temp and density
def evaluate_species(species, ref_folder, temp_test_folder, dens_test_folder, snr_values, n_realizations, tol_T, tol_logN, seed=0):
    rng = np.random.default_rng(seed)

    # Temperature metrics (absolute K)
    m_T = run_single_param(ref_folder, temp_test_folder, "temperature_0", snr_values, n_realizations, tol_T, rng)
    T_snr80 = snr_at_target_fraction(m_T, target=0.8)
    T_auc   = auc_fraction_vs_logsnr(m_T)

    # Density: convert true and estimate to log10 before comparing.
    # We approximate by telling run_single_param to compute metric on linear values then we post-convert:
    # -> easiest: run_single_param but with the test folder containing log10 densities already.
    # If your test files store linear densities, ensure they are converted before passing to run_single_param.
    # Here we'll call run_single_param and then post-convert metrics by re-running but converting truths/ests inside function
    # For clarity and robustness, we'll re-run a density-specialized routine below:

    # Density-specialized runner (computes in log10 space)
    def run_density_logspace(ref_folder, test_folder, target_param, snr_values, n_realizations, tol_log, rng):
        vamp = CrossCorrelationVampire(config={
            "reference_folder": ref_folder,
            "target_parameter": target_param
        })
        per_snr_true = {s: [] for s in snr_values}
        per_snr_est  = {s: [] for s in snr_values}
        files = sorted([f for f in os.listdir(test_folder) if f.endswith(".npz")])
        for fname in tqdm(files, desc=f"density_tests:{os.path.basename(test_folder)}"):
            path = os.path.join(test_folder, fname)
            x, y, truth = load_xy_truth(path, wanted_keys=(target_param,))
            if target_param not in truth:
                continue
            true_val = truth[target_param]
            for snr in snr_values:
                for _ in range(n_realizations):
                    y_noisy = add_noise_rms(y, snr, rng)
                    state = (x, y_noisy.tolist(), [], [], [], {})
                    new_state = vamp._run_method(state, None)
                    desc = new_state[2]; ests = new_state[3]
                    try:
                        est_val = ests[desc.index(target_param)]
                    except Exception:
                        est_val = np.nan
                    per_snr_true[snr].append(true_val)
                    per_snr_est[snr].append(est_val)

        # convert to log10 and compute metrics
        metrics = {}
        for snr in snr_values:
            tv = np.asarray(per_snr_true[snr], float)
            ev = np.asarray(per_snr_est[snr], float)
            # convert positive linear to log10; if already log10, this will be wrong — ensure your files use linear density
            # We'll try: if values span > 50, assume linear densities; if ~[0-10] assume log10 already.
            need_log = np.nanmedian(np.abs(tv)) > 20  # heuristic: large numbers => linear
            if need_log:
                tv = safe_log10_arr(tv); ev = safe_log10_arr(ev)
            ok = np.isfinite(tv) & np.isfinite(ev)
            if ok.sum() == 0:
                metrics[snr] = dict(n=0, rmse=np.nan, bias=np.nan, frac_within=np.nan)
                continue
            tv, ev = tv[ok], ev[ok]
            rmse = float(np.sqrt(np.mean((ev - tv)**2)))
            bias = float(np.mean(ev - tv))
            frac_within = float(np.mean(np.abs(ev - tv) <= tol_log))
            metrics[snr] = dict(n=int(tv.size), rmse=rmse, bias=bias, frac_within=frac_within)
        return metrics

    m_N = run_density_logspace(ref_folder, dens_test_folder, "density_0", snr_values, n_realizations, tol_logN, rng)
    N_snr80 = snr_at_target_fraction(m_N, target=0.8)
    N_auc   = auc_fraction_vs_logsnr(m_N)

    score = np.sqrt(T_snr80 * N_snr80) if np.isfinite(T_snr80) and np.isfinite(N_snr80) else max(snr_values)+1
    auc_combo = 0.5 * (T_auc + N_auc)

    return {
        "species": species,
        "T_metrics": m_T,
        "N_metrics": m_N,
        "T_SNR80": T_snr80,
        "N_SNR80": N_snr80, 
        "AUC_T": T_auc,
        "AUC_N": N_auc,
        "Score": score,
        "AUC_combo": auc_combo
    }

# -----------------------
# Save/load checkpoint
# -----------------------
def save_result(res, outdir="results_cache"):
    os.makedirs(outdir, exist_ok=True)
    fname = os.path.join(outdir, f"{res['species']}.json")
    with open(fname, "w") as f:
        json.dump(res, f, indent=2)

def load_existing_results(outdir="results_cache"):
    if not os.path.isdir(outdir):
        return {}
    out = {}
    for fn in os.listdir(outdir):
        if fn.endswith(".json"):
            with open(os.path.join(outdir, fn)) as f:
                out[fn.replace(".json","")] = json.load(f)
    return out

# -----------------------
# Parallel runner
# -----------------------
def worker(args):
    sp, ref_f, ttest_f, dtest_f, snr_values, n_realizations, tol_T, tol_logN, seed = args
    print(f"Process started for {sp} ...")
    res = evaluate_species(sp, ref_f, ttest_f, dtest_f,
                           snr_values, n_realizations, tol_T, tol_logN, seed)
    save_result(res)   # checkpoint immediately
    return res

# -----------------------
# Main
# -----------------------
if __name__ == "__main__":
    outdir = "results_cache"
    existing = load_existing_results(outdir)

    tasks = []
    for sp, (ref_f, ttest_f, dtest_f) in species_cfg.items():
        if sp in existing:   # skip already completed
            print(f"Skipping {sp}, result already cached.")
            continue
        tasks.append((sp, ref_f, ttest_f, dtest_f, snr_values, n_realizations, tol_T, tol_logN, 42))

    results = list(existing.values())  # start with cached ones

    with ProcessPoolExecutor(max_workers=10) as exe:  # adjust to node capacity
        futs = [exe.submit(worker, t) for t in tasks]
        for fut in as_completed(futs):
            try:
                res = fut.result()
                results.append(res)
            except Exception as e:
                print("Worker failed:", e)

    # Now you have `results` complete
    ranked = sorted(results, key=lambda r: (np.inf if not np.isfinite(r["Score"]) else r["Score"],
                                            - ( -np.inf if not np.isfinite(r["AUC_combo"]) else r["AUC_combo"] )))

    print("\n=== Species ranking by robustness (best first) ===")
    for i, r in enumerate(ranked, 1):
        print(f"{i:2d}. {r['species']:6s}  Score={r['Score']:.3g} "
              f"(T_SNR80={r['T_SNR80']:.3g}, N_SNR80={r['N_SNR80']:.3g})  AUC={r['AUC_combo']:.3g}")
