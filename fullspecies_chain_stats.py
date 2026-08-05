import os
import numpy as np
import pandas as pd
from core.garlic import GARLIC
from projects.cross_correlation_vampire import CrossCorrelationVampire
from projects.filter_vampire import FilterVampire
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm

# --- Configuration ---
slab_folder = "/scratch/s4950836/so2_focus"
species = {
    "CH4": "/scratch/s4950836/ch4_reference",
    "H2S": "/scratch/s4950836/h2s_reference",
    "H2O": "/scratch/s4950836/h2o_reference",
    "NH3": "/scratch/s4950836/nh3_reference",
    "CO2": "/scratch/s4950836/co2_reference",
    "CO": "/scratch/s4950836/co_reference",
    "C2H2": "/scratch/s4950836/c2h2_reference",
    "SO2": "/scratch/s4950836/so2_reference"
}
num_cores = 32

# --- Build reusable pipeline ---
modules = []
for mol, ref in species.items():
    modules.extend([
        CrossCorrelationVampire(config={
            "reference_folder": ref,
            "target": mol,
            "parameter": ["temperature", "density"],
        }),
        FilterVampire(config={"target": mol})
    ])
pipeline = GARLIC(modules)

# --- Helper to run pipeline on one file ---
def run_on_file(path):
    data = np.load(path)
    wl_key = next(k for k in data if "wave" in k)
    flux_key = next(k for k in data if "flux" in k or "intens" in k)

    x = data[wl_key]
    y = data[flux_key]

    # truth
    true_params = {}
    for k in data.keys():
        if k.startswith(("temperature_", "density_", "molecule_")):
            v = data[k]
            true_params[k] = v.item() if v.shape == () else v

    # init state
    desc, est, err = [], [], []
    n_species = len([k for k in data if k.startswith("molecule_")])
    for i in range(n_species):
        mol = str(data[f"molecule_{i}"])
        desc.append(f"molecule_{i}")
        est.append(mol)
        err.append(None)

        for p in ["temperature", "density"]:
            desc.append(f"{p}_{i}")
            est.append(None)
            err.append(None)

    state = (x, y, desc, est, err, {})
    final_state = pipeline.run(state)

    # collect results
    results = []
    for d, e, er in zip(final_state[2], final_state[3], final_state[4]):
        if d.startswith(("temperature_", "density_")):
            results.append({
                "file": os.path.basename(path),
                "parameter": d.split("_")[0],  # temperature or density
                "idx": int(d.split("_")[1]),
                "species": final_state[3][final_state[2].index(f"molecule_{d.split('_')[1]}")],
                "est": e,
                "err_low": er[0] if er else None,
                "err_high": er[1] if er else None,
                "true": true_params.get(d, None)
            })
    return results, true_params

# --- Run over all slab files ---
all_results = []
all_truths = {}
files = [
    os.path.join(slab_folder, fname)
    for fname in sorted(os.listdir(slab_folder))
    if fname.endswith(".npz")
]

def process_file(fpath):
    res, truth = run_on_file(fpath)
    return os.path.basename(fpath), res, truth

with ProcessPoolExecutor(max_workers=num_cores) as executor:
    futures = {executor.submit(process_file, f): f for f in files}
    for future in tqdm(as_completed(futures), total=len(futures), desc="Processing slabs"):
        fname, res, truth = future.result()
        all_results.extend(res)
        all_truths[fname] = truth

df = pd.DataFrame(all_results)
print("Collected", len(df), "predictions")

# --- Compute statistics ---
stats = []
for (species_name, param), group in df.groupby(["species", "parameter"]):
    group = group.dropna(subset=["est", "true"])
    if group.empty:
        continue

    offsets = group["est"] - group["true"]
    mean_bias = offsets.mean()
    rmse = np.sqrt((offsets**2).mean())

    uncert = (group["err_low"].fillna(0) + group["err_high"].fillna(0)) / 2
    mean_uncert = uncert.mean()

    corr = np.corrcoef(offsets.abs(), uncert)[0,1] if len(group) > 1 else np.nan
    coverage = np.mean(
        (group["true"] >= group["est"] - group["err_low"]) &
        (group["true"] <= group["est"] + group["err_high"])
    )

    stats.append({
        "species": species_name,
        "parameter": param,
        "bias": mean_bias,
        "rmse": rmse,
        "mean_uncert": mean_uncert,
        "corr_offset_uncert": corr,
        "coverage": coverage
    })

stats_df = pd.DataFrame(stats)
print("\n=== Summary statistics ===")
print(stats_df)

# --- SO2 abundance relation ---
so2_stats = []
for fname, truth in all_truths.items():
    # require SO2 truth
    so2_keys = [k for k in truth if "molecule_" in k and truth[k] == "SO2"]
    if not so2_keys:
        continue
    so2_idx = int(so2_keys[0].split("_")[1])

    so2_density = truth.get(f"density_{so2_idx}", None)
    if so2_density is None:
        continue

    # get SO2 estimate
    row = df[(df.file == fname) & (df.species == "SO2") & (df.parameter == "density")]
    if row.empty:
        continue

    est = row["est"].values[0]
    true = row["true"].values[0]
    error = est - true

    # compare to ratios with other species
    for k, v in truth.items():
        if k.startswith("density_") and not k.endswith(str(so2_idx)):
            rel = so2_density / v if v > 0 else np.nan
            so2_stats.append({
                "file": fname,
                "other_idx": k,
                "rel_abundance": rel,
                "so2_error": error
            })

so2_df = pd.DataFrame(so2_stats)
if not so2_df.empty:
    corr = so2_df[["rel_abundance", "so2_error"]].corr().iloc[0,1]
    print("\nSO2 abundance-error correlation:", corr)
else:
    print("\nNo SO2 abundance analysis possible")

# save results if needed
df.to_csv("all_results_so2focus.csv", index=False)
stats_df.to_csv("summary_stats_so2focus.csv", index=False)
so2_df.to_csv("so2_abundance_stats_so2focus.csv", index=False)
