import json
import os
import sys

import yaml

PARAMS_FILE = os.environ.get("PARAMS_FILE", "params.yaml")
METRICS_FILE = "metrics.json"


def load_gate() -> dict[str, float]:
    with open(PARAMS_FILE) as f:
        return yaml.safe_load(f)["gate"]


# min_f1 is a floor for f1, max_fpr_identity a ceiling for fpr_identity
def gate_failures(metrics: dict[str, float], gate: dict[str, float]) -> list[str]:
    failures = []
    for key, limit in gate.items():
        bound, name = key.split("_", 1)
        value = metrics.get(name)
        if bound == "min":
            ok = value is not None and value >= limit
        elif bound == "max":
            ok = value is not None and value <= limit
        else:
            sys.exit(f"gate key {key} must start with min_ or max_")
        if not ok:
            failures.append(f"{name} = {value} ({'minimum' if bound == 'min' else 'maximum'} {limit})")
    return failures


def main() -> None:
    with open(METRICS_FILE) as f:
        metrics = json.load(f)

    gate = load_gate()
    failures = gate_failures(metrics, gate)
    if failures:
        sys.exit("Quality gate FAILED: " + "; ".join(failures))
    names = [key.split("_", 1)[1] for key in gate]
    print("Quality gate passed: " + ", ".join(f"{name} {metrics[name]:.4f}" for name in names))


if __name__ == "__main__":
    main()
