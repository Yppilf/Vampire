import numpy as np
from core.vampire import Vampire, State
from typing import Any, List, Tuple

def _is_numeric_array(x):
    try:
        np.asarray(x, dtype=float)
        return True
    except Exception:
        return False

def _asymmetric_to_up_down(err):
    """
    Normalize various err representations to (down, up) numeric tuple.
    Accepts:
      - None -> (None, None)
      - single number -> (val, val)
      - tuple/list (low, high) -> (low, high)
    """
    if err is None:
        return (None, None)
    if isinstance(err, (list, tuple, np.ndarray)):
        if len(err) >= 2:
            try:
                low = float(err[0]) if err[0] is not None else None
                high = float(err[1]) if err[1] is not None else None
                return (low, high)
            except Exception:
                return (None, None)
        elif len(err) == 1:
            try:
                v = float(err[0])
                return (v, v)
            except Exception:
                return (None, None)
    else:
        # scalar
        try:
            v = float(err)
            return (v, v)
        except Exception:
            return (None, None)

class CombineStatesVampire(Vampire):
    """
    Combine window states: concatenate spectra, combine parameter estimates.
    For numeric parameters uses inverse-variance weighting when variances available,
    otherwise simple mean. Propagates asymmetric errors: up & down combined separately.
    """

    def _validate_config(self) -> None:
        # optionally allow weighting by confidence in meta: config["use_confidence_weights"]
        self.config.setdefault("use_confidence_weights", False)

    def _run_method(self, state: State, step_prefix: str = "") -> State:
        X, Y, desc, est, err, meta = state

        if "results" not in meta:
            raise ValueError("CombineStatesVampire expects meta['results']")

        states = meta["results"]
        if len(states) == 0:
            raise ValueError("meta['results'] is empty")

        # print(f"[COMBINE] Found {len(states)} state results to combine")

        xs, ys = [], []
        window_ranges = []
        all_desc = []

        # Collect per-parameter entries: gidx -> list[(val, down, up, conf)]
        per_param_entries = {}
        global_desc = []
        per_window_meta = []

        # ---------- SCAN ALL WINDOWS ----------
        for si, st in enumerate(states):
            x_i, y_i, desc_i, est_i, err_i, meta_i = st
            # print(f"[DBG] STATE[{si}] desc={desc_i}, meta={meta_i}")

            # track wavelength coverage
            if len(x_i) > 1:
                xs.append(np.array(x_i))
                ys.append(np.array(y_i))
                window_ranges.append((float(x_i[0]), float(x_i[-1])))

            # record global parameter order
            for dd in desc_i:
                if dd not in global_desc:
                    global_desc.append(dd)

            # collect vals
            if est_i is None:
                # print(f"[WARN] STATE[{si}] has no estimates, skipping values")
                continue

            # Saving diagnostic data for testing
            window_record = {
                "range": (float(x_i[0]), float(x_i[-1])) if len(x_i) > 1 else None,
                "desc": list(desc_i),
                "est": list(est_i) if est_i is not None else None,
                "err": list(err_i) if err_i is not None else None,
                "conf": {}   # to be filled below
            }

            for j, name in enumerate(desc_i):
                gidx = global_desc.index(name)
                val = est_i[j] if j < len(est_i) else None
                verr = err_i[j] if (err_i is not None and j < len(err_i)) else None
                vdown, vup = _asymmetric_to_up_down(verr)

                conf = meta_i.get("correlations", {}).get(name, {}).get("confidence", None)

                # Diagnostics
                window_record["conf"][name] = conf

                if gidx not in per_param_entries:
                    per_param_entries[gidx] = []
                per_param_entries[gidx].append((val, vdown, vup, conf))

            per_window_meta.append(window_record)

        # ---------- STITCH SPECTRA ----------
        if len(xs) == 0:
            # print("[DBG] No spectra provided; returning empty X,Y")
            X_out = np.array([])
            Y_out = np.array([])
        else:
            order = np.argsort([x[0] for x in xs])
            xs_sorted = [xs[i] for i in order]
            ys_sorted = [ys[i] for i in order]
            X_out = xs_sorted[0].copy()
            Y_out = ys_sorted[0].copy()

            for i in range(1, len(xs_sorted)):
                x_new = xs_sorted[i]
                y_new = ys_sorted[i]
                mask = x_new > X_out[-1]
                # print(f"[DBG] Window {i} contributes {np.sum(mask)} new points")
                if np.any(mask):
                    X_out = np.concatenate([X_out, x_new[mask]])
                    Y_out = np.concatenate([Y_out, y_new[mask]])

        # ---------- COMBINE PARAMS ----------
        est_out = [None] * len(global_desc)
        err_out = [None] * len(global_desc)
        conf_out = [None] * len(global_desc)

        for gidx, name in enumerate(global_desc):
            entries = per_param_entries.get(gidx, [])

            if not entries:
                print(f"[WARN] Param {name}: no entries in any window")
                continue

            # numeric filtering
            clean = []
            ignored = 0
            for (v, d, u, c) in entries:
                try:
                    if v is None:
                        raise ValueError("none")
                    v_f = float(v)
                    if np.isnan(v_f) or np.isinf(v_f):
                        raise ValueError("nan/inf")
                    clean.append((v_f, d, u, c))
                except Exception:
                    ignored += 1
                    continue

            if not clean:
                # print(f"[WARN] Param {name}: all invalid numeric entries ignored")
                continue

            # print(f"[DBG] Param {name}: kept {len(clean)} of {len(entries)}, dropped {ignored}")

            arr = np.array([v for (v,_,_,_) in clean])
            down_arr = np.array([float(d) if d is not None else np.nan for (_,d,_,_) in clean])
            up_arr   = np.array([float(u) if u is not None else np.nan for (_,_,u,_) in clean])
            conf_arr = np.array([float(c) if c is not None else np.nan for (_,_,_,c) in clean])

            # weighted vs unweighted
            if np.isnan(conf_arr).all():
                mean_val = np.nanmean(arr)
                lo = np.nanmean(down_arr) if not np.isnan(down_arr).all() else None
                hi = np.nanmean(up_arr)   if not np.isnan(up_arr).all()   else None
                mean_conf = np.nanmean(conf_arr) if not np.isnan(conf_arr).all() else None
                # print(f"[DBG] Param {name}: simple mean={mean_val} lo={lo} hi={hi}")
            else:
                conf_fixed = np.where(np.isnan(conf_arr), np.nanmin(conf_arr)/10.0, conf_arr)
                w = conf_fixed / np.nansum(conf_fixed)
                mean_val = np.nansum(arr * w)
                lo = np.sqrt(np.nansum((down_arr*w)**2)) if not np.isnan(down_arr).all() else None
                hi = np.sqrt(np.nansum((up_arr  *w)**2)) if not np.isnan(up_arr).all()   else None
                mean_conf = np.nansum(conf_arr * w)
                # print(f"[DBG] Param {name}: weighted mean={mean_val} lo={lo} hi={hi}")

            est_out[gidx] = mean_val
            err_out[gidx] = (lo, hi)
            conf_out[gidx] = mean_conf

        # ---------- RETURN ----------
        message = f"Combined {len(states)} windows: " + "; ".join(
            f"[{mn:.3f},{mx:.3f}]" for mn,mx in window_ranges
        )
        new_meta = {
            "message": message,
            "n_windows": len(states),
            "window_ranges": window_ranges,
            "source": "CombineStatesVampire",
            "per_window": per_window_meta,
            "confidences": conf_out,
        }
        # print(f"[COMBINE DONE] {message}")

        return (X_out.tolist(), Y_out.tolist(),
                list(global_desc), est_out, err_out, new_meta)

