import numpy as np
from core.vampire import Vampire, State

class FastFeatureVampire(Vampire):

    def _validate_config(self):
        pass

    def _run_method(self, state: State, step_prefix=""):

        X, Y, desc, est, err, meta = state

        if "results" not in meta:
            raise ValueError("FastFeatureVampire expects meta['results']")

        states = meta["results"]

        out_meta = {
            "per_window": []
        }

        for st in states:

            _, _, desc_i, est_i, err_i, meta_i = st

            conf_dict = meta_i.get("correlations", {})

            out_meta["per_window"].append({
                "desc": desc_i,
                "est": est_i,
                "err": err_i,
                "conf": {
                    k: v.get("confidence", None)
                    for k, v in conf_dict.items()
                }
            })

        # dummy placeholders
        return (
            [],   # X
            [],   # Y
            [],   # desc
            [],   # est
            [],   # err
            out_meta
        )