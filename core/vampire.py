from abc import ABC, abstractmethod
from typing import List, Tuple, Dict, Any, Union
import time

State = Tuple[
    List[Any],   # X
    List[Any],   # Y
    List[str],   # param_desc
    List[float], # param_est
    List[float], # param_err
    Dict[str, Any]  # return_output / extra_metrics
]

class Vampire(ABC):
    def __init__(self, config: Dict[str, Any] = {}) -> None:
        self.config = config
        self._validate_config()
        self._log = []
        self._sublog = []

    def _validate(self, state: State) -> None:
        """Validates the input data of the module"""
        if len(state[0]) != len(state[1]):
            raise ValueError("X and Y must be the same length")
        
        if len(state[2]) != len(state[3]) or len(state[3]) != len(state[4]):
            raise ValueError("Parameter descriptions, estimates and error lists must be the same length")

    @abstractmethod
    def _validate_config(self) -> None:
        """Check method-specific config keys / value ranges"""
        pass

    def run(self, state: State, step_prefix: str = "") -> State:
        self._validate(state)
        start = time.time()
        result = self._run_method(state, step_prefix)
        elapsed = time.time() - start

        # Extract message
        _, _, _, _, _, meta = result
        message = meta.get("message", "No message")

        # Collect self log entry
        self_log = [{
            "step": step_prefix,
            "module": self.__class__.__name__,
            "duration": elapsed,
            "message": message,
            "sublog": self._sublog
        }]

        self._log = self_log
        
        return result

    def get_log(self) -> List[Dict[str, Any]]:
        return getattr(self, "_log", [])

    @abstractmethod
    def _run_method(self, state: State, step_prefix: str = "") -> State:
        """Should return a tuple
        (new_X, new_Y, new_param_desc, new_param_est, new_param_err, extra_metrics)
        """
        pass

    def log_run(self, result: State, elapsed: float) -> State:
        log_entry = {
            "module": type(self).__name__,
            "name": self.config.get("name"),
            "duration": elapsed,
            "message": result[5].get("message", ""),
        }
        result[5].setdefault("log", []).append(log_entry)
        return result


