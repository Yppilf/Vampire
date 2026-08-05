import os, time
import numpy as np
from typing import Dict, Any, List, Tuple
from core.vampire import Vampire, State
from modules.mockSpectra.convolver import Convolver
from modules.mockSpectra.molecule import Molecule
from modules.mockSpectra.slabModel import SlabModel

class FilterVampire(Vampire):
    def _validate_config(self) -> None:
        if "target" not in self.config:
            raise ValueError("Missing 'target' species in config.")

    def _run_method(self, state: State, _) -> State:
        # retrieve the parameters of the species we want to filter
        X, Y, desc, est, err, extra = state

        try:
            temp, dens = self._get_species_params(self.config["target"], desc, est)

            # Generate a mock spectrum
            conv = Convolver("modules/mockSpectra/data/convolver_data/JWST_MIRI_MRS.json", wavelength_overlap="minimal", resolving_power="mean")
            conv.readResolvingModel()   

            molecules = [Molecule(self.config["target"])]   # Assume only most abundant isotope
            slab = SlabModel(molecules, conv, [dens], [temp], emitting_radii=[0.5], distance=155, normalize=False)
            slab.generate_spectrum(verbose=False)

            # Remove mock spectrum from input
            mock_flux = np.interp(X, slab.wavelength, slab.flux)
            Y_filtered = Y - mock_flux

            # Return output state
            extra["message"] = f"Filtered {self.config["target"]}: T={temp:.1f} K, N={dens:.2e}"
            new_state = (X, Y_filtered, desc, est, err, extra)
        except Exception as e:
            extra["message"] = f"Skipped filtering {self.config["target"]} (error: {e})"
            new_state = state
        return new_state
    
    def _get_species_params(self, target, desc, est):
        mol_idx = None
        for d, e in zip(desc, est):
            if d.startswith("molecule_") and e == target:
                mol_idx = int(d.split("_")[1])
                break
        if mol_idx is None:
            raise ValueError(f"Target molecule {target} not found in state!")

        temp_param = f"temperature_{mol_idx}"
        dens_param = f"density_{mol_idx}"

        if temp_param in desc and dens_param in desc:
            temp_idx = desc.index(temp_param)
            dens_idx = desc.index(dens_param)

            temp_est = est[temp_idx]
            dens_est = est[dens_idx]
            return float(temp_est), float(dens_est)
        else:
            raise ValueError(f"Parameters for {target} not found in state")

