from core.vampire import Vampire, State

class EchoVampire(Vampire):
    def _validate_config(self) -> None:
        if "name" in self.config and not isinstance(self.config["name"], str):
            raise ValueError("'name' in config must be a string")

    def _run_method(self, state: State, _) -> State:
        X, Y, desc, est, err, meta = state
        name = self.config.get("name", "UnnamedEcho")
        meta["message"] = f"Echo module '{name}' ran successfully"
        return (X, Y, desc, est, err, meta)
