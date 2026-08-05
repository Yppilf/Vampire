import os
import numpy as np
import pandas as pd
from tqdm import tqdm
from scipy.interpolate import interp1d
import multiprocessing as mp

from modules.mockSpectra.slabModel import SlabModel
from modules.mockSpectra.molecule import Molecule
from modules.mockSpectra.convolver import Convolver


# ============================================================
# CONFIG
# ============================================================

root_folder = "/scratch/s4950836/multicomponent_minds_testset"
output_root = "/scratch/s4950836/blind_test_spectra_multicomponent"

neg_folder = os.path.join(output_root, "negatives")
pos_folder = os.path.join(output_root, "positives")

os.makedirs(neg_folder, exist_ok=True)
os.makedirs(pos_folder, exist_ok=True)

species = "SO2"
distance_pc = 100
so2_emitting_radius = 0.5  # AU

# Number of CPU cores to use
N_CORES = 16  # or set manually


# ============================================================
# Parameter space
# ============================================================

temps = np.arange(100, 900, 100, dtype=float)
logcds = np.arange(13, 18, 0.5, dtype=float)
cds = (10 ** logcds).astype(float)

parameter_grid = [(float(cd), float(temp)) for cd in cds for temp in temps]

print(f"Total slab models to generate: {len(parameter_grid)}")
print(f"Using {N_CORES} CPU cores")


# ============================================================
# Global convolver initializer (per worker)
# ============================================================

global_convolver = None

def init_worker():
    global global_convolver

    global_convolver = Convolver(
        "modules/mockSpectra/data/convolver_data/JWST_MIRI_MRS.json",
        wavelength_overlap="minimal",
        resolving_power="mean"
    )
    global_convolver.readResolvingModel()


# ============================================================
# Worker function
# ============================================================

def generate_so2_spectrum(params):

    cd, temp = params

    try:

        mol = Molecule(species)

        slab = SlabModel(
            molecules=[mol],
            convolver=global_convolver,
            densities=[float(cd)],
            temperatures=[float(temp)],
            emitting_radii=[float(so2_emitting_radius)],
            distance=distance_pc,
            normalize=False
        )

        slab.generate_spectrum(verbose=False)

        return (cd, temp, slab.wavelength.copy(), slab.flux.copy())

    except Exception as e:

        print(f"[ERROR] Failed CD={cd:.3e}, T={temp}: {e}")
        return None


# ============================================================
# Precompute SO2 spectra (parallel)
# ============================================================

print("\nPrecomputing SO2 spectra in parallel...\n")

so2_spectra = {}

with mp.Pool(
    processes=N_CORES,
    initializer=init_worker
) as pool:

    results = list(
        tqdm(
            pool.imap_unordered(generate_so2_spectrum, parameter_grid),
            total=len(parameter_grid),
            desc="Generating slabs",
            smoothing=0.1
        )
    )

for result in results:

    if result is None:
        continue

    cd, temp, wave, flux = result
    so2_spectra[(cd, temp)] = (wave, flux)

print(f"\nSuccessfully generated {len(so2_spectra)} spectra\n")


# ============================================================
# Copy negatives
# ============================================================

print("Copying negatives...")

background_files = sorted(
    f for f in os.listdir(root_folder)
    if f.endswith(".npz")
)

for bg_file in tqdm(background_files):

    src = os.path.join(root_folder, bg_file)
    dst = os.path.join(neg_folder, bg_file)

    os.system(f"cp {src} {dst}")

print("Negatives copied\n")


# ============================================================
# Generate positives
# ============================================================

print("Injecting positives...\n")

rows = []

keys = list(so2_spectra.keys())

for bg_file in tqdm(background_files):

    bg_path = os.path.join(root_folder, bg_file)

    data = np.load(bg_path, allow_pickle=True)

    x_bg = np.array(data["wavelength"], dtype=float)
    y_bg = np.array(data["flux"], dtype=float)

    cd, temp = keys[np.random.randint(len(keys))]

    so2_wave, so2_flux = so2_spectra[(cd, temp)]

    interp = interp1d(
        so2_wave,
        so2_flux,
        bounds_error=False,
        fill_value=0
    )

    y_injected = y_bg + interp(x_bg)

    out_file = os.path.join(pos_folder, bg_file)

    np.savez(
        out_file,
        wavelength=x_bg,
        flux=y_injected,
        so2_cd=cd,
        so2_temp=temp
    )

    rows.append({
        "background_file": bg_file,
        "so2_cd": cd,
        "so2_temp": temp
    })


# ============================================================
# Save CSV reference
# ============================================================

df = pd.DataFrame(rows)

csv_path = os.path.join(pos_folder, "positive_injections.csv")

df.to_csv(csv_path, index=False)

print(f"\nSaved {len(rows)} positive spectra")
print(f"CSV saved to: {csv_path}")
print("\nDONE.")