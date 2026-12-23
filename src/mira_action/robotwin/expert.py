"""Run the native RoboTwin planner in its own Python process."""

import json
import sys
from pathlib import Path

import numpy as np

from .runtime import setup_runtime


def plan(case, folder):
    _, task = setup_runtime(case, folder, plan=True)
    try:
        task.play_once()
        if not task.plan_success or not task.check_success():
            raise RuntimeError(f"Expert failed for {case['task']} seed {case['seed']}")
        arrays = {}
        for arm in ("left", "right"):
            for i, segment in enumerate(getattr(task, f"{arm}_joint_path")):
                for field in ("position", "velocity"):
                    arrays[f"{arm}_{i}_{field}"] = segment[field]
        with (folder / "plan.tmp").open("wb") as f:
            np.savez_compressed(f, **arrays)
        (folder / "plan.tmp").replace(folder / "plan.npz")
    finally:
        task.close_env()


if __name__ == "__main__":
    plan(json.loads(sys.argv[1]), Path(sys.argv[2]))
