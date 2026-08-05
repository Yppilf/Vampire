import os
import numpy as np

def cosine_similarity(a, b):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))

def compute_interference_for_species(ref_folder_species, ref_folder_so2,
                                     wl_key_name="wavelength", flux_key_name="flux"):
    """
    Load reference npz files for `species` and for SO2, compute max cosine similarity.
    Assumes spectra are comparable (same wavelength grid or already interpolated).
    """
    def load_fluxes(folder):
        fps = sorted([f for f in os.listdir(folder) if f.endswith(".npz")])
        spectra = []
        for fn in fps:
            d = np.load(os.path.join(folder, fn))
            # auto-detect flux key
            flux_key = next((k for k in d.files if "flux" in k or "intens" in k), None)
            if flux_key is None:
                continue
            spectra.append(np.asarray(d[flux_key], float))
        return spectra

    sp_specs = load_fluxes(ref_folder_species)
    so2_specs = load_fluxes(ref_folder_so2)
    if len(sp_specs) == 0 or len(so2_specs) == 0:
        return 0.0  # fallback if something missing

    max_sim = -1.0
    for s in sp_specs:
        for t in so2_specs:
            sim = cosine_similarity(s, t)
            if sim > max_sim:
                max_sim = sim
    return float(max_sim)

def normalize_array_minmax(arr, clip=(0.0,1.0)):
    a = np.array(arr, dtype=float)
    if np.all(np.isnan(a)):
        return np.zeros_like(a)
    mn = np.nanmin(a)
    mx = np.nanmax(a)
    if mn == mx:
        # constant array -> return ones for positive constant else zeros
        return np.ones_like(a) * (1.0 if mx > 0 else 0.0)
    norm = (a - mn) / (mx - mn)
    lo, hi = clip
    norm = np.clip(norm, lo, hi)
    return norm

def rank_species(
    species_cfg,            # dict: species -> (ref_folder, temp_test_folder, dens_test_folder)
    auc_strict_dict,        # dict: species -> AUC_strict (float)  [precomputed from your pipeline]
    so2_ref_folder,         # folder path for SO2 reference npz files
    w_auc=0.6, w_interf=0.4,
    include_amplitude=False,
    amp_dict=None          # dict: species -> amplitude metric (optional)
):
    species_list = [s for s in species_cfg.keys() if s != "SO2"]
    # Build arrays
    aucs = []
    interfs = []
    amps = []
    for sp in species_list:
        auc = auc_strict_dict.get(sp, np.nan)
        aucs.append(auc)
        ref_folder_sp = species_cfg[sp][0]
        I = compute_interference_for_species(ref_folder_sp, so2_ref_folder)
        interfs.append(I)
        if include_amplitude:
            amps.append(float(amp_dict.get(sp, np.nan)) if amp_dict else np.nan)

    aucs = np.array(aucs, float)
    interfs = np.array(interfs, float)
    if include_amplitude:
        amps = np.array(amps, float)

    # Replace NaNs with neutral values: AUC->min, Interf->0, Amp->median (or 0)
    aucs[np.isnan(aucs)] = np.nanmin(aucs[~np.isnan(aucs)]) if np.any(~np.isnan(aucs)) else 0.0
    interfs[np.isnan(interfs)] = 0.0
    if include_amplitude:
        amps[np.isnan(amps)] = 0.0

    # Normalize to [0,1]
    auc_n = normalize_array_minmax(aucs)
    interf_n = normalize_array_minmax(interfs)
    if include_amplitude:
        amp_n = normalize_array_minmax(amps)

    # Compose final score (higher -> filter earlier)
    scores = []
    for i, sp in enumerate(species_list):
        score = w_auc * auc_n[i] + w_interf * interf_n[i]
        if include_amplitude:
            # give amplitude small weight if used (example weight 0.1)
            score = 0.9 * score + 0.1 * amp_n[i]
        scores.append((sp, float(score), float(aucs[i]), float(interfs[i])))

    # sort descending (higher score => more urgent to filter first)
    scores_sorted = sorted(scores, key=lambda x: -x[1])
    return scores_sorted

auc_strict_dict = {
    "CO": 0.362,
    "H2O": 0.36,
    "NH3": 0.348,
    "CH4": 0.476,
    "SO2": 0.994,
    "H2S": 0.415,
    "CO2": 0.362,
    "C2H2": 0.317,
    "OH": 0.141,
    "HCN": np.nan,
}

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

so2_ref_folder = species_cfg["SO2"][0]  # the SO2 reference folder

ranking = rank_species(
    species_cfg=species_cfg,
    auc_strict_dict=auc_strict_dict,
    so2_ref_folder=so2_ref_folder,
    w_auc=0.6, w_interf=0.4,     # weights (can tune)
    include_amplitude=False       # ignore amplitude for now
)

for rank, (sp, score, auc_val, interf_val) in enumerate(ranking, 1):
    print(f"{rank:2d}. {sp:6s} Score={score:.3f}  AUC={auc_val:.3f}  Interference={interf_val:.3f}")
