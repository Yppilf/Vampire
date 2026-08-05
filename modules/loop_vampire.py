from core.vampire import Vampire, State
from core.garlic import GARLIC
from typing import Callable

class LoopVampire(Vampire):
    def _validate_config(self) -> None:
        if "subchain" not in self.config:
            raise ValueError("LoopVampire requires a 'subchain' (GARLIC instance) in config")
        if "mode" not in self.config or self.config["mode"] not in {"while", "for"}:
            raise ValueError("LoopVampire config must specify 'mode': 'while' or 'for'")
        if self.config["mode"] == "for" and "max_iter" not in self.config:
            raise ValueError("For loop requires 'max_iter'")
        if self.config["mode"] == "while" and "condition" not in self.config:
            raise ValueError("While loop requires a callable 'condition' function")

    def _run_method(self, state: State, step_prefix: str = "") -> State:
        subchain: GARLIC = self.config["subchain"]
        mode = self.config["mode"]
        iteration = 0

        self._sublog = []

        if mode == "for":
            max_iter = self.config["max_iter"]
            for i in range(max_iter):   # corrected range, see note below
                state = subchain.run(state, step_prefix=f"{step_prefix}.{iteration}")
                if hasattr(subchain, "get_log"):
                    iter_logs = subchain.get_log()
                    self._sublog.append(iter_logs)
                iteration += 1

        elif mode == "while":
            condition_fn: Callable[[State], bool] = self.config["condition"]
            while condition_fn(state):
                state = subchain.run(state, step_prefix=f"{step_prefix}.{iteration}")
                if hasattr(subchain, "get_log"):
                    iter_logs = subchain.get_log()
                    self._sublog.extend(iter_logs)
                iteration += 1

        # Save combined logs in self._log (or however your class stores logs)
        message = f"Loop with mode '{mode}' ran successfully for {iteration} iterations"
        # self._log = [{
        #     "step": step_prefix,
        #     "module": self.__class__.__name__,
        #     "duration": 0,  # you can compute real duration if you want
        #     "message": message
        # }]

        state[5]["message"] = message

        # print(self._log, self._sublog)
        return state

    def get_subchains(self, step_prefix: str):
        subchain = self.config["subchain"]
        return [(f"{step_prefix}", subchain)]


