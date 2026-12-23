"""Collect the clean RoboTwin training split with the policy's camera rig."""

import argparse
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import traceback

from .protocol import CAMERAS, RESOURCES, TASKS, write


def training_cases(task="all", seed=None):
    rows = [json.loads(line) for line in (RESOURCES / "clean400.jsonl").read_text().splitlines()]
    return [
        dict(row, task_config="demo_clean")
        for row in rows
        if task in ("all", row["task"]) and seed in (None, row["seed"])
    ]


def make_plan(case, folder):
    env = os.environ.copy()
    python = env.get("ROBOTWIN_PYTHON", sys.executable)
    if "ROBOTWIN_PYTHON" in env:
        source = Path(__file__).resolve().parents[1]
        curobo = Path(env["ROBOTWIN_ROOT"]) / "envs/curobo/src"
        env["PYTHONPATH"] = os.pathsep.join([str(source), str(curobo)])
    subprocess.run(
        [python, "-m", "mira_action.robotwin.expert", json.dumps(case), str(folder)],
        env=env,
        check=True,
    )


def load_plan(path):
    import numpy as np

    paths = {"need_plan": False}
    with np.load(path, allow_pickle=False) as data:
        for arm in ("left", "right"):
            segments = paths[f"{arm}_joint_path"] = []
            while f"{arm}_{len(segments)}_position" in data:
                prefix = f"{arm}_{len(segments)}_"
                segments.append(
                    dict(
                        status="Success",
                        position=data[prefix + "position"],
                        velocity=data[prefix + "velocity"],
                    )
                )
    return paths


def append_frame(handle, views, tick):
    import cv2
    import h5py
    import numpy as np

    if "time/physics_tick" not in handle:
        handle.create_dataset("time/physics_tick", (0,), maxshape=(None,), dtype="i8")
    ticks = handle["time/physics_tick"]
    i = len(ticks)
    ticks.resize(i + 1, axis=0)
    ticks[i] = tick
    for name in CAMERAS:
        jpeg, values, valid = views[name]
        rgb = cv2.imdecode(jpeg, cv2.IMREAD_COLOR)
        if (
            rgb is None
            or rgb.shape != (240, 320, 3)
            or values.shape != rgb.shape
            or valid.shape != rgb.shape[:2]
            or not np.isfinite(values).all()
        ):
            raise ValueError(f"Invalid camera frame {i} for {name}")
        group = handle.require_group(f"observation/{name}")
        if i == 0:
            group.create_dataset("rgb", (0,), maxshape=(None,), dtype=h5py.vlen_dtype("u1"))
            for key, shape, dtype in (("ccm", values.shape, "f4"), ("ccm_valid", valid.shape, "?")):
                group.create_dataset(
                    key,
                    (0, *shape),
                    maxshape=(None, *shape),
                    chunks=(1, *shape),
                    dtype=dtype,
                    compression="lzf",
                )
        for key, value in (("rgb", jpeg.ravel()), ("ccm", values - 0.5), ("ccm_valid", valid)):
            group[key].resize(i + 1, axis=0)
            group[key][i] = value


def sample_expert(task, capture):
    """Sample at 15 Hz on the simulator clock, including the exact final tick."""
    from .robotwin.runtime import ClockedScene

    dt = task.scene.get_timestep()
    ticks = []

    def record():
        capture(task.scene.ticks)
        ticks.append(task.scene.ticks)

    class SamplingScene(ClockedScene):
        def step(self):
            super().step()
            if self.ticks == round(len(ticks) / (15 * dt)):
                record()

    task.scene = SamplingScene(task.scene)
    record()
    task.play_once()
    if task.scene.ticks != ticks[-1]:
        record()
    if len(ticks) < 2 or not task.plan_success or not task.check_success():
        raise RuntimeError("Expert replay did not complete the task")
    return len(ticks)


def replay(case, folder):
    import h5py
    import torch

    from .datasets.robotwin_indexed_ccm import CANONICAL_REST_ID
    from .robotwin.observation import Capture
    from .robotwin.runtime import setup_runtime

    r, task = setup_runtime(case, folder)
    try:
        from description.utils.generate_episode_instructions import generate_episode_descriptions

        task.set_path_lst(load_plan(folder / "plan.npz"))
        renderer = Capture()
        partial = folder / "episode.partial.hdf5"
        with h5py.File(partial, "w") as handle, torch.no_grad():

            def record(tick):
                views, *_ = renderer.views(r, task, r.actual_state(task.robot))
                append_frame(handle, views, tick)

            frames = sample_expert(task, record)
            random.seed(case["seed"])
            descriptions = generate_episode_descriptions(case["task"], [task.info["info"]], 100)
            seen = descriptions[0]["seen"] if descriptions else []
            if len(seen) != 100 or not all(s.strip() for s in seen):
                raise ValueError("Missing seen instructions for this scene")
            handle["metadata/json"] = json.dumps(dict(case=case, instructions=dict(seen=seen)))
        partial.replace(folder / "episode.hdf5")
        row = dict(
            **case,
            variant="clean",
            embodiment="aloha-agilex",
            cameras=CAMERAS,
            canonical_policy="fixed",
            canonical_rest_id=CANONICAL_REST_ID,
            hdf5=f"../episodes/{folder.name}/episode.hdf5",
            frames=frames,
            instruction=seen[0],
            task_success=True,
            arrays_verified=True,
        )
        write(folder / "result.json", row)
        return row
    finally:
        task.close_env(clear_cache=True)


def update_index(index, rows):
    previous = json.loads(index.read_text()) if index.is_file() else []
    episodes = {(r["task"], r["seed"]): r for r in previous + rows}
    write(index, sorted(episodes.values(), key=lambda r: (r["task"], r["episode"])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--task", choices=["all", *TASKS], default="all")
    parser.add_argument("--seed", type=int)
    parser.add_argument(
        "--list", action="store_true", help="Print selected cases without simulation"
    )
    args = parser.parse_args()
    cases = training_cases(args.task, args.seed)
    if not cases:
        parser.error("No matching clean training case")
    if args.list:
        for case in cases:
            print(json.dumps(case))
        return
    if not os.environ.get("ROBOTWIN_ROOT"):
        parser.error("Set ROBOTWIN_ROOT to the RoboTwin checkout")
    os.environ["ROBOTWIN_ROOT"] = str(Path(os.environ["ROBOTWIN_ROOT"]).resolve())
    os.environ.setdefault("ROBOTWIN_RENDER_DEVICE", "cuda:0")
    root = args.output.resolve()
    index = root / "indices/train.json"
    rows = []
    for case in cases:
        folder = root / "episodes" / f"{case['task']}_{case['seed']}"
        folder.mkdir(parents=True, exist_ok=True)
        result = folder / "result.json"
        try:
            if result.is_file() and (folder / "episode.hdf5").is_file():
                row = json.loads(result.read_text())
            else:
                if not (folder / "plan.npz").is_file():
                    make_plan(case, folder)
                row = replay(case, folder)
            rows.append(row)
            print(f"{folder.name}: {row['frames']} frames", flush=True)
        except Exception:
            traceback.print_exc()
            print(f"Failed: {folder.name}", file=sys.stderr, flush=True)
    if len(rows) != len(cases):
        raise SystemExit(f"Collected {len(rows)}/{len(cases)}. Rerun to retry failed cases.")
    update_index(index, rows)
    print(f"Indexed {len(rows)} episodes in {index}")


if __name__ == "__main__":
    main()
