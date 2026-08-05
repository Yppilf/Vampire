import os
import numpy as np
from scipy.stats import pearsonr
from typing import Dict, Any, List, Tuple, Union
from core.vampire import Vampire, State

class CrossCorrelationVampire(Vampire):
    def _validate_config(self) -> None:
        if "reference_folder" not in self.config:
            raise ValueError("Missing 'reference_folder' in config.")
        if not os.path.isdir(self.config["reference_folder"]):
            raise ValueError(f"Reference folder '{self.config['reference_folder']}' does not exist.")
        if "target" not in self.config:
            raise ValueError("Missing 'target' in config.")
        if "parameter" not in self.config:
            raise ValueError("Missing 'parameter' in config.")

    def _run_method(self, state: State, _) -> State:
        x, y, desc, est, err, meta = state
        target = self.config["target"]       # e.g. "H2O"
        param_cfg = self.config["parameter"] # e.g. "temperature" or ["temperature","density"]
        # print(f"[INFO] Running vampire module for {target}::{param_cfg}")

        # canonicalize parameter list
        if isinstance(param_cfg, str):
            params = [param_cfg]
        elif isinstance(param_cfg, (list, tuple)):
            params = list(param_cfg)
        else:
            raise ValueError("config['parameter'] must be a string or list of strings")

        # find molecule index in state (desc/est)
        mol_idx = None
        for d, e in zip(desc, est):
            if d.startswith("molecule_") and e == target:
                # name is like 'molecule_4' -> index 4
                try:
                    mol_idx = int(d.split("_", 1)[1])
                    break
                except Exception:
                    continue
        if mol_idx is None:
            raise ValueError(f"Target molecule {target} not found in state!")

        # Build list of state parameter names (temperature_{mol_idx}, density_{mol_idx}, ...)
        state_params = [f"{p}_{mol_idx}" for p in params]
        # Build reference keys expected in each reference file (param_0)
        ref_param_keys = [f"{p}_0" for p in params]

        # ensure params present in the state desc (append if missing)
        idxs = []
        for sp in state_params:
            if sp not in desc:
                desc.append(sp)
                est.append(None)
                err.append((None, None))
            idxs.append(desc.index(sp))  # indices in the arrays where to write results

        # Use normalized copy of y for correlation, but keep original y for return
        y_orig = np.array(y)
        try:
            y_normalized = self._normalize_spectrum(np.array(y_orig))
        except Exception as e:
            print(f"[ERROR] Normalizing spectrum failed: {e}")
            raise

        # Compute correlations once -> returns list of (ref_obj, r, p)
        try:
            correlations = self._compute_correlations(
                y_normalized,
                self.config["reference_folder"],
                x
            )
        except Exception as e:
            print(f"[ERROR] Computing correlations failed: {e}")
            raise

        # For each requested parameter, build a per-parameter list (param_value, r, p) and estimate
        results_for_params = {}
        for param_key in ref_param_keys:
            per_param_list = []
            for ref_obj, r, p in correlations:
                # skip if correlation is invalid
                if r is None or p is None:
                    continue
                # read parameter value from reference if present
                try:
                    if param_key in ref_obj:
                        val = ref_obj[param_key]
                        # convert numpy scalar/array to Python float if needed
                        # if an array exists, try first element
                        if isinstance(val, np.ndarray):
                            if val.size == 1:
                                val = float(val)
                            else:
                                # fallback: not a scalar - try first element (shouldn't happen in well-formed refs)
                                val = float(val.flatten()[0])
                        else:
                            val = float(val)
                        per_param_list.append((val, float(r), float(p)))
                    else:
                        # reference missing this key -> skip; this is expected for mixed folder contents
                        continue
                except Exception as e:
                    # can't read value from reference -> skip
                    print(f"[WARN] Could not read {param_key} from reference: {e}")
                    continue

            # call existing estimator on this per-parameter list
            est_val, err_val, confidence = self._estimate_from_correlations(per_param_list, pval_threshold=0.8)
            results_for_params[param_key] = (est_val, err_val, len(per_param_list))

        # Write results back into state arrays
        messages = []
        for (state_param, idx, param_key) in zip(state_params, idxs, ref_param_keys):
            est_val, err_val, n_used = results_for_params.get(param_key, (None, (None, None), 0))
            est[idx] = est_val
            err[idx] = err_val
            # store correlations info per parameter in meta for debugging/plots
            meta["correlations"] = meta.get("correlations", {})
            meta["correlations"][state_param] = {
                "n_used": n_used,
                "confidence": confidence
                # you can store more (e.g. top entries) if desired
            }
            # message (format carefully)
            try:
                if est_val is None:
                    messages.append(f"{param_key}: None. Confidence: {confidence:.3f}")
                else:
                    messages.append(f"{param_key}: {float(est_val):.2e} ± ({float(err_val[0]):.2e},{float(err_val[1]):.2e}). Confidence: {confidence:.3f}")
            except Exception as e:
                print(f"[WARN] Could not format message properly: {e}")
                messages.append(f"{param_key} (formatting error)")

        meta["message"] = "Estimates > " + ";  ".join(messages)
        # Return original (non-normalized) y so downstream modules can subtract in original units
        return (x, y_orig.tolist(), desc, est, err, meta)


    # -------------------------
    # Helper methods (unchanged signatures, small tweaks)
    # -------------------------
    def _normalize_spectrum(self, y: np.ndarray) -> np.ndarray:
        norm = np.linalg.norm(y)
        return y / norm if norm != 0 else y

    def _reference_iterator(self, folder: str):
        files = sorted(f for f in os.listdir(folder) if f.endswith(".npz"))
        if not files:
            raise ValueError("[ERROR] No reference .npz files found")

        for file in files:
            path = os.path.join(folder, file)
            try:
                yield np.load(path, mmap_mode='r')
            except Exception as e:
                print(f"[WARN] Failed to load {file}: {e}")
                continue

    def _compute_correlations(self, y: np.ndarray, folder: str, x):
        if len(y) == 0:
            raise ValueError("[ERROR] Input spectrum (y) is empty")

        correlations = []

        x_min, x_max = np.min(x), np.max(x)

        for ref in self._reference_iterator(folder):

            if 'flux' not in ref or 'wavelength' not in ref:
                correlations.append((ref, None, None))
                continue

            try:
                ref_x = ref['wavelength']
                ref_flux = ref['flux']

                # CRITICAL: slice BEFORE anything else
                mask = (ref_x >= x_min) & (ref_x <= x_max)

                if not np.any(mask):
                    correlations.append((ref, None, None))
                    continue

                ref_x_slice = ref_x[mask]
                ref_flux_slice = ref_flux[mask]

                if ref_flux_slice.size < 2 or np.allclose(ref_flux_slice, ref_flux_slice[0]):
                    correlations.append((ref, None, None))
                    continue

                # interpolate only small slice
                ref_flux_interp = np.interp(x, ref_x_slice, ref_flux_slice)

                r, p = pearsonr(y, ref_flux_interp)

                correlations.append((ref, float(r), float(p)))

            except Exception as e:
                print(f"[WARN] Failed correlation: {e}")
                correlations.append((ref, None, None))

        return correlations

    def _estimate_from_correlations(
        self,
        correlations: List[Tuple[float, float, float]],
        pickTop: int = 5,
        pval_threshold: float = 0.2
    ) -> Tuple[Union[float,None], Tuple[Union[float,None],Union[float,None]], float]:
        """
        correlations: list of tuples (param_value, r, p) for a *single* parameter.
        Returns (mean_estimate, (err_low, err_high)) or (None, (None,None)) if impossible.
        """
        if not correlations:
            return None, (None, None), None

        # filter out entries missing p/r/param
        filtered = [(param, r, p) for param, r, p in correlations
                    if (param is not None) and (r is not None) and (p is not None)]

        if not filtered:
            return None, (None, None), None

        # filter by p-value threshold
        filtered = [t for t in filtered if t[2] <= pval_threshold]
        if not filtered:
            return None, (None, None), None

        # sort by absolute correlation descending
        filtered.sort(key=lambda x: abs(x[1]), reverse=True)

        top = filtered if pickTop is None else filtered[:max(1, pickTop)]

        params = []
        weights = []
        coefficients = []
        for param, r, p in top:
            try:
                pv = float(param)
            except Exception:
                continue
            # weight design: emphasise strong correlation and low p-value
            w = max(0.0, abs(r) * (1.0 - p))
            params.append(pv)
            weights.append(w)
            coefficients.append(r)

        if len(params) == 0 or np.sum(weights) == 0:
            # fallback: try absolute-correlation weights ignoring p
            params = [float(pv) for pv, r, p in top]
            weights = [abs(r) for pv, r, p in top]
            if np.sum(weights) == 0:
                # final fallback uniform weights
                weights = [1.0] * len(params)

        params = np.array(params, dtype=float)
        weights = np.array(weights, dtype=float)
        weights /= weights.sum()

        mean = float(np.sum(weights * params))

        # weighted percentiles (16th/84th)
        lower = self._weighted_percentile(params, weights, 16)
        upper = self._weighted_percentile(params, weights, 84)

        # guard against nan
        if np.isnan(lower) or np.isnan(upper):
            # fallback to simple std-based CI
            std = float(np.sqrt(np.average((params - mean)**2, weights=weights)))
            lower = mean - std
            upper = mean + std

        err_low = max(0.0, mean - float(lower))
        err_high = max(0.0, float(upper) - mean)

        confidence = np.mean(coefficients)

        return mean, (err_low, err_high), confidence

    def _weighted_percentile(self, data, weights, percentile):
        """Compute weighted percentile robustly."""
        data = np.asarray(data, dtype=float)
        weights = np.asarray(weights, dtype=float)
        if data.size == 0:
            return np.nan
        # sort
        order = np.argsort(data)
        data = data[order]
        weights = weights[order]
        cdf = np.cumsum(weights)
        if cdf[-1] == 0:
            return data[int(len(data) * percentile / 100.0)]
        cdf = cdf / cdf[-1]
        return float(np.interp(percentile/100.0, cdf, data))
