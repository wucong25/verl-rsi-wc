"""Read-only readiness checks; does not initialize accelerator runtimes."""
import importlib.util
import os
import sys


def inspect(stage=None):
    result = {"python": sys.version.split()[0], "platform": sys.platform,
              "single_account_only": True, "training_checked": False,
              "modules": {n: importlib.util.find_spec(n) is not None for n in ("yaml", "torch", "torch_npu")},
              "cann_environment": bool(os.environ.get("ASCEND_HOME_PATH"))}
    if stage is not None:
        result["stage_files"] = {n: (stage / n).is_file() for n in ("run-arm.sh", "baseline/resolved.yaml")}
    result["note"] = "Presence only; run target preparation and Hydra audit before training. No strict-account qualification."
    return result
