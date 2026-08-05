from core.vampire import Vampire, State
from core.garlic import GARLIC
from typing import Callable, List

class ConditionalVampire(Vampire):
    def _validate_config(self) -> None:
        cfg = self.config
        if "conditions" not in cfg or "branches" not in cfg:
            raise ValueError("ConditionalVampire requires 'conditions' and 'branches' in config")
        if not isinstance(cfg["conditions"], list) or not isinstance(cfg["branches"], list):
            raise TypeError("'conditions' and 'branches' must be lists")
        if len(cfg["conditions"]) != len(cfg["branches"]):
            raise ValueError("conditions and branches must have the same length")
        if "fallback" in cfg and not isinstance(cfg["fallback"], GARLIC):
            raise TypeError("'fallback' must be a GARLIC instance if provided")

    def _run_method(self, state: State, step_prefix: str = "") -> State:
        conditions: List[Callable[[State], bool]] = self.config["conditions"]
        branches: List[GARLIC] = self.config["branches"]

        self._sublog = []  # Important: reset sublog

        for i, (condition, branch) in enumerate(zip(conditions, branches)):
            if condition(state):
                result = branch.run(state, step_prefix=step_prefix)
                message = "Condition evaluated and chain ran"
                result[5]["message"] = message

                # Grab structured log from branch
                if hasattr(branch, "get_log"):
                    branch_log = branch.get_log()
                    self._sublog.extend(branch_log)
                return result

        # If fallback exists
        if "fallback" in self.config:
            fallback = self.config["fallback"]
            result = fallback.run(state, step_prefix=step_prefix)
            message = "Condition resulted in fallback, fallback pipeline ran"
            result[5]["message"] = message

            if hasattr(fallback, "get_log"):
                fallback_log = fallback.get_log()
                self._sublog.extend(fallback_log)

            return result

        # No branch hit
        state[5]["message"] = "No conditions matched. Returned original state."
        self._sublog = []  # explicitly set to empty
        return state



