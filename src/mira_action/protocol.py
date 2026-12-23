"""Shared RoboTwin evaluation split. No ML dependencies."""

import hashlib
import json
from pathlib import Path
from collections import Counter

RESOURCES = Path(__file__).resolve().parent / "resources"
CAMERAS = ["head_camera", "left_camera", "right_camera"]
TASKS = (
    "adjust_bottle",
    "beat_block_hammer",
    "click_bell",
    "dump_bin_bigbin",
    "lift_pot",
    "move_playingcard_away",
    "place_burger_fries",
    "place_can_basket",
)
TILT = json.loads((RESOURCES / "tilt10.json").read_text())
ROUTES = {t: ("native", "position") if t == "lift_pot" else ("low10", "proprio") for t in TASKS}


def cases(task="all", seed=None):
    rows = [json.loads(line) for line in (RESOURCES / "random800.jsonl").read_text().splitlines()]
    if (
        Counter(r["task"] for r in rows) != Counter({t: 100 for t in TASKS})
        or len({(r["task"], r["seed"]) for r in rows}) != 800
    ):
        raise ValueError("Expected 100 distinct random scenes per task")
    for row in rows:
        view = "center66_wide60" if row["task"] == "dump_bin_bigbin" else "center66"
        if row["camera"] != view or not row["instruction"].strip() or view not in TILT["head"]:
            raise ValueError(f"Invalid camera or instruction in {row}")
        row["task_config"] = "demo_randomized"
    selected = [r for r in rows if task in ("all", r["task"]) and seed in (None, r["seed"])]
    if not selected:
        raise ValueError("No task/seed match in the released split")
    return selected


def neural_seed(case, cycle):
    key = f"{case['task']}_{case['seed']}"
    return int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) % 1000000000 + cycle


def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, default=str) + "\n")
    tmp.replace(path)
