import os, ast, json
import numpy as np
import pandas as pd
from tqdm import tqdm
from scipy.interpolate import interp1d

from projects.cross_correlation_vampire_v4 import CrossCorrelationVampire
from projects.wavelength_partition_vampire import WavelengthPartitionVampire
from modules.parallel_processing_vampire import ParallelProcessingVampire
from projects.combine_states_vampire import CombineStatesVampire
from modules.mockSpectra.slabModel import SlabModel
from modules.mockSpectra.molecule import Molecule
from modules.mockSpectra.convolver import Convolver
from core.garlic import GARLIC

# -------------------------
# CONFIG
# -------------------------
root_folder = "/scratch/s4950836/multicomponent_minds_allspecies"
reference_root = "/scratch/s4950836"
species = "SO2"
parameters = ["temperature", "density"]
distance_pc = 100  # for SO2 slab spectrum
so2_emitting_radius = 0.5  # AU
output_folder = "/scratch/s4950836/so2_injection_csvs_multicomponent_allspecies_v2"
os.makedirs(output_folder, exist_ok=True)

# -------------------------
# Injection grid
# -------------------------
cd_vals = [1e14, 1e15, 1e16, 1e17, 1e18, 1e19]
temp_vals = [100, 200, 300, 400, 500, 600, 700, 800, 900]
injection_scenarios = [(c, t) for c in cd_vals for t in temp_vals]
injection_scenarios.insert(0, (None, None))  # Scenario 0: background only
injection_scenarios = injection_scenarios[5:10]
idx_offset=5

# -------------------------
# Load convolver for SO2
# -------------------------
# Replace with your actual convolver initialization
convolver = Convolver("modules/mockSpectra/data/convolver_data/JWST_MIRI_MRS.json", wavelength_overlap="minimal", resolving_power="mean")
convolver.readResolvingModel()  # if needed

# -------------------------
# Helper: load background NPZ
# -------------------------
def load_background(path):
    data = np.load(path, allow_pickle=True)
    x = np.array(data["wavelength"], dtype=float)
    y = np.array(data["flux"], dtype=float)

    molecules = []
    numeric_params = {}

    for k in data.files:
        if k.startswith("molecule_"):
            idx = int(k.split("_")[1])
            molecules.append((idx, str(data[k])))
        elif any(k.startswith(p) for p in ["temperature_", "density_", "emitting_radius_"]):
            numeric_params[k] = np.array(data[k], dtype=float) if len(np.array(data[k]).shape) > 0 else float(data[k])
    molecules.sort(key=lambda t: t[0])
    return x, y, numeric_params, molecules

# -------------------------
# Helper: build Vampire state
# -------------------------
def build_state_for_vampire(x, y, molecules, parameters, additional_params=None):
    """
    Build Vampire state.
    additional_params: list of (desc, est, err) to append (for injected molecules)
    """
    desc = []
    est = []
    err = []

    # Existing molecules
    for idx, name in molecules:
        desc.append(f"molecule_{idx}")
        est.append(name)
        err.append(None)

    # Skip base parameters for SO2, since we add them explicitly later
    for idx, _name in molecules:
        if idx != so2_idx:
            for p in parameters:
                desc.append(f"{p}_{idx}")
                est.append(None)
                err.append((None, None))

    # Add only real fitted parameters
    if additional_params is not None:
        for d, e, er in additional_params:
            desc.append(d)
            est.append(e)
            err.append(er)


    return x, y.tolist(), desc, est, err, {}

# -------------------------
# MAIN LOOP
# -------------------------
interp_cache = {}
background_files = sorted([f for f in os.listdir(root_folder) if f.endswith(".npz")])
TOPN = 5

df_windows = pd.read_csv("window_clusters.csv")
df_windows["slabs_present"] = df_windows["slabs_present"].apply(ast.literal_eval)
windows = df_windows[["window_start", "window_end"]].values.tolist()

# -------------------------
# Precompute SO2 spectra for all scenarios
# -------------------------
so2_spectra = {}

for cd, temp in injection_scenarios:
    if cd is None:
        continue

    try:
        so2_mol = Molecule("SO2")
        slab = SlabModel(
            molecules=[so2_mol],
            convolver=convolver,
            densities=[cd],
            temperatures=[temp],
            emitting_radii=[so2_emitting_radius],
            distance=distance_pc,
            normalize=False
        )
        slab.generate_spectrum(verbose=False)

        so2_spectra[(cd, temp)] = (slab.wavelength.copy(), slab.flux.copy())
    except:
        print(f"[ERROR] An error occured while generating the slab for T={temp}, CD={cd:.3e}")

print(f"Precomputed {len(so2_spectra)} SO2 slabs.")

# Precompute references on interpolated wavelength grid
prewindowed_root = os.path.join(reference_root, species.lower() + "_reference_prewindowed2")
def module_factory(xw, yw, wmin, wmax):

    folder = os.path.join(
        prewindowed_root,
        f"window_{wmin:.2f}_{wmax:.2f}"
    )

    return CrossCorrelationVampire(config={
        "reference_folder": folder,
        "target": species,
        "parameter": parameters,
        "preinterpolated": True,
        "name": f"X_{wmin:.2f}_{wmax:.2f}"
    })

partitioner = WavelengthPartitionVampire(config={
    "windows": windows,
    "module_factory": module_factory
})

pipeline = GARLIC([
    partitioner,
    ParallelProcessingVampire(config={"n_processes": 1}),
    CombineStatesVampire(config={"use_confidence_weights": False})
])

# -------------------------
# Build cache for interpolated SO2 spectra
# -------------------------
interp_cache = {}

cache_hits = 0
cache_misses = 0

for scenario_idx, (cd, temp) in enumerate(injection_scenarios):
    print(f"\n=== Scenario {scenario_idx+idx_offset}: cd={cd}, temp={temp} ===")
    rows = []
    window_dump = []

    unique_grids = set()

    for fileIdx,bg_file in enumerate(background_files):
        bg_path = os.path.join(root_folder, bg_file)

        try:
            x_bg, y_bg, numeric_params, molecules = load_background(bg_path)
            grid_key = (
                len(x_bg),
                np.round(x_bg[0], 8),
                np.round(x_bg[-1], 8)
            )
            unique_grids.add(grid_key)
        except Exception as e:
            print(f"[ERROR] Failed to load background {bg_file}: {e}")
            continue

        # -------------------------
        # Generate SO2 spectrum if scenario > 0
        # -------------------------
        total_flux = y_bg.copy()
        molecules_mod = molecules.copy()

        if cd is not None and temp is not None:

            # cache key = wavelength grid + scenario
            cache_key = (grid_key, cd, temp)

            # -------------------------
            # CACHE HIT
            # -------------------------
            if cache_key in interp_cache:
                interp_flux = interp_cache[cache_key]
                cache_hits += 1

            # -------------------------
            # CACHE MISS
            # -------------------------
            else:
                so2_wave, so2_flux = so2_spectra[(cd, temp)]

                # MUCH faster than interp1d for one-shot interpolation
                interp_flux = np.interp(
                    x_bg,
                    so2_wave,
                    so2_flux,
                    left=0.0,
                    right=0.0
                )

                interp_cache[cache_key] = interp_flux
                cache_misses += 1

            total_flux += interp_flux
            if (fileIdx + 1) % 10 == 0:
                total = cache_hits + cache_misses
                hitrate = cache_hits / total if total > 0 else 0

                print(
                    f"[CACHE] hits={cache_hits} "
                    f"misses={cache_misses} "
                    f"hitrate={hitrate:.3f} "
                    f"size={len(interp_cache)}"
                )

        so2_idx = len(molecules_mod)
        molecules_mod.append((so2_idx, "SO2"))
        additional_params = [(f"temperature_{so2_idx}", None, (None, None)),
                        (f"density_{so2_idx}", None, (None, None))]

        # -------------------------
        # Build Vampire state
        # -------------------------
        state = build_state_for_vampire(x_bg, total_flux, molecules_mod, parameters, additional_params)

        # -------------------------
        # Run Pipeline
        # -------------------------
        try:
            Xc, Yc, desc, est, err, meta = pipeline.run(state)
        except Exception as e:
            print(f"[ERROR] Pipeline failed on {bg_file}: {e}")
            continue

        # Base fields
        row = {
            "scenario_idx": scenario_idx+idx_offset,
            "cd_injected": cd,
            "temp_injected": temp,
            "background_file": bg_file,
            "n_windows": meta.get("n_windows", None),
            "window_ranges": meta.get("window_ranges", None),
        }

        # -------------------------
        # Identify SO2 indices
        # -------------------------
        # SO2 was appended last, so its base index = len(molecules_mod)-1
        so2_idx = len(molecules_mod) - 1

        temp_name = f"temperature_{so2_idx}"
        dens_name = f"density_{so2_idx}"

        # -------------------------
        # Extract combined estimates
        # -------------------------
        # Build lookup from desc array
        desc_index = {name: i for i, name in enumerate(desc)}

        def copy_estimate_for(name, pretty):
            if name in desc_index:
                i = desc_index[name]
                val = est[i]
                lo, hi = err[i]
                row[f"{pretty}_est"]    = val
                row[f"{pretty}_err_lo"] = lo
                row[f"{pretty}_err_hi"] = hi

                if i < len(meta.get("confidences", [])):
                    row[f"{pretty}_conf"] = meta["confidences"][i]
                else:
                    row[f"{pretty}_conf"] = None
            else:
                # parameter not present
                row[f"{pretty}_est"]     = None
                row[f"{pretty}_err_lo"]  = None
                row[f"{pretty}_err_hi"]  = None
                row[f"{pretty}_conf"]    = None

        copy_estimate_for(temp_name, "so2_temp")
        copy_estimate_for(dens_name, "so2_dens")

        # -------------------------
        # Per-window values
        # -------------------------
        pw_est_temp, pw_lo_temp, pw_hi_temp, pw_conf_temp = [], [], [], []
        pw_est_dens, pw_lo_dens, pw_hi_dens, pw_conf_dens = [], [], [], []

        for w in meta.get("per_window", []):
            wdesc = w.get("desc", [])
            west  = w.get("est", [])
            werr  = w.get("err", [])
            wconf = w.get("conf", {})

            # window lookup
            w_idx = {name: i for i, name in enumerate(wdesc)}

            # TEMP
            if temp_name in w_idx:
                i = w_idx[temp_name]
                v = west[i]
                lo, hi = werr[i]
                pw_est_temp.append(v)
                pw_lo_temp.append(lo)
                pw_hi_temp.append(hi)
                pw_conf_temp.append(wconf.get(temp_name, None))
            else:
                pw_est_temp.append(None); pw_lo_temp.append(None)
                pw_hi_temp.append(None);  pw_conf_temp.append(None)

            # DENSITY
            if dens_name in w_idx:
                i = w_idx[dens_name]
                v = west[i]
                lo, hi = werr[i]
                pw_est_dens.append(v)
                pw_lo_dens.append(lo)
                pw_hi_dens.append(hi)
                pw_conf_dens.append(wconf.get(dens_name, None))
            else:
                pw_est_dens.append(None); pw_lo_dens.append(None)
                pw_hi_dens.append(None);  pw_conf_dens.append(None)

        # serialize into CSV-safe repr
        row["so2_temp_perwin_est"]    = repr(pw_est_temp)
        row["so2_temp_perwin_err_lo"] = repr(pw_lo_temp)
        row["so2_temp_perwin_err_hi"] = repr(pw_hi_temp)
        row["so2_temp_perwin_conf"]   = repr(pw_conf_temp)

        row["so2_dens_perwin_est"]    = repr(pw_est_dens)
        row["so2_dens_perwin_err_lo"] = repr(pw_lo_dens)
        row["so2_dens_perwin_err_hi"] = repr(pw_hi_dens)
        row["so2_dens_perwin_conf"]   = repr(pw_conf_dens)

        rows.append(row)

        print(f"Finished slab {fileIdx}/{len(background_files)}")

    # Save CSV for this scenario
    print(f"Found {len(unique_grids)} unique wavelength grids")
    output_csv = os.path.join(output_folder, f"so2_scenario_{scenario_idx+idx_offset}.csv")
    pd.DataFrame(rows).to_csv(output_csv, index=False)
    print(f"Saved {output_csv}")
