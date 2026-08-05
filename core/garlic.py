from .vampire import State, Vampire
from typing import List, Tuple, Dict, Any, Union

class GARLIC:
    """
    GARLIC (General Algorithms for Research Library Information Chain)
    Manages sequential execution of Vampire modules and tracks performance.

    Attributes:
    modules (List[Vampire]): A list representing a sequential pipeline of Vampire modules.
    log (List[Dict[str, Any]]): Stores run-time logs and metrics.
    """

    def __init__(self, modules: List[Vampire]) -> None:
        self.modules = modules
        self._log: List[Dict[str, Any]] = []

    def run(self, state: State, step_prefix: str = "") -> State:
        all_logs = []
        for i, module in enumerate(self.modules):
            full_prefix = f"{step_prefix}.{i}" if step_prefix else str(i)
            state = module.run(state, step_prefix=full_prefix)

            # Get logs from the module after it ran
            if hasattr(module, "get_log"):
                module_logs = module.get_log()
                # print(module_logs)
                all_logs.append(module_logs)

        self._log = all_logs
        return state


    def get_log(self) -> List[Dict[str, Any]]:
        """Returns the execution log with metrics."""
        return self._log

    def get_log_with_prefix(self, parent_prefix: str = "") -> List[Dict[str, Any]]:
        logs = []
        for i, module in enumerate(self.modules):
            prefix = f"{parent_prefix}.{i}" if parent_prefix else str(i)
            if hasattr(module, "get_log"):
                for entry in module.get_log():
                    # Ensure nested steps are fully qualified
                    if not entry["step"].startswith(prefix):
                        entry["step"] = prefix
                    logs.append(entry)
        return logs

    def print_log(self, indent_level=0):
        def _print(logs, indent_level):
            indent = "  " * indent_level
            for item in logs:
                if isinstance(item, dict):
                    print(f"{indent}Step {item['step']}: {item['module']}")
                    print(f"{indent}  Duration: {item['duration']:.4e}")
                    print(f"{indent}  Message: {item['message']}")
                    if item['sublog']:
                        _print(item['sublog'], indent_level + 1)
                elif isinstance(item, list):
                    _print(item, indent_level)
                else:
                    print(f"{indent}[Unknown item type in log: {type(item)}]")

        _print(self.get_log(), indent_level)
