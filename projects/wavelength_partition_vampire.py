import numpy as np
from core.vampire import Vampire, State

class WavelengthPartitionVampire(Vampire):
    """
    Takes an input state (X, Y, desc, est, err, meta) and splits
    it into multiple substates based on wavelength windows. For each
    window, it creates a (module, state) pair and outputs a structure
    that ParallelProcessingVampire can consume.
    """

    def _validate_config(self):
        if "windows" not in self.config:
            raise ValueError("Must supply 'windows' = list of (λ_min, λ_max)")
        if "module_factory" not in self.config:
            raise ValueError("Must supply module_factory(xw, yw, wl_min, wl_max) -> VampireModule")

    def _run_method(self, state, step_prefix=""):
        x, y, desc, est, err, meta = state

        # Convert to numpy for masking
        x = np.asarray(x)
        y = np.asarray(y)

        windows = self.config["windows"]
        factory = self.config["module_factory"]

        jobs = []

        for wl_min, wl_max in windows:
            mask = (x >= wl_min) & (x <= wl_max)

            if not np.any(mask):
                continue

            xw = x[mask].copy()
            yw = y[mask].copy()

            substate = (
                xw.tolist(),
                yw.tolist(),
                desc.copy(),
                est.copy(),
                err.copy(),
                {"window": (wl_min, wl_max)}
            )

            jobs.append((
                factory,        # callable (pickleable if top-level)
                (xw, yw, wl_min, wl_max),
                substate
            ))

        return (
            [],                    # X ok
            [],                    # Y ok
            [],                    # desc
            [],                    # est
            [],                    # err
            {"jobs": jobs,
             "message": f"Created {len(jobs)} window tasks"}
        )
