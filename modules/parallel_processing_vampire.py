import multiprocessing as mp
from core.vampire import Vampire, State
import os
import numpy as np

# ========= TOP LEVEL HELPER (multiprocessing requires this) =========
def _parallel_run_helper(args):
    """
    args = (module, config, state, step_prefix)
    Must be at top level to be pickleable.
    """
    factory, factory_args, state, step_prefix = args

    xw, yw, wl_min, wl_max = factory_args

    module = factory(xw, yw, wl_min, wl_max)

    result = module.run(state, step_prefix=step_prefix)
    logs = module.get_log() if hasattr(module, "get_log") else []

    return result, logs

class ParallelProcessingVampire(Vampire):
    """
    Expects incoming state to have:
        meta["jobs"] = [(module, config, state), ...]

    Returns:
        state with meta["results"] = [state1, state2, ...]
                         meta["logs"]    = [log1, log2, ...]
                         meta["message"] = "Parallel execution completed..."
    """

    def _validate_config(self):
        if "n_processes" not in self.config:
            self.config["n_processes"] = mp.cpu_count()
        if not isinstance(self.config["n_processes"], int):
            raise TypeError("'n_processes' must be int")

    def _run_method(self, state: State, step_prefix: str = "") -> State:
        X, Y, desc, est, err, meta = state

        if "jobs" not in meta:
            raise ValueError("ParallelProcessingVampire expects meta['jobs'] = [(module, state), ...]")

        jobs = meta["jobs"]

        # Build args list for workers
        args = [
            (factory, factory_args, st, f"{step_prefix}.{i}")
            for i, (factory, factory_args, st) in enumerate(jobs)
        ]

        with mp.Pool(self.config["n_processes"]) as pool:
            results_with_logs = pool.map(_parallel_run_helper, args)

        # Unpack worker results
        results = [r[0] for r in results_with_logs]
        logs    = [r[1] for r in results_with_logs]

        # Build sublog in same structure GARLIC expects
        # Flatten one level, because each log is itself a list of dicts
        self._sublog = []
        for log_list in logs:
            self._sublog.extend(log_list)

        new_meta = {
            "results": results,
            "logs": logs,
            "message": f"Parallel execution completed for {len(results)} jobs"
        }

        # Return a minimal state, all meaningful results in meta
        return ([], [], [], [], [], new_meta)
