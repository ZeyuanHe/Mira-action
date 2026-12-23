"""Tilt10 Aloha CCM input/output contract; no expert future inputs."""

import hashlib
import json
from pathlib import Path

import numpy as np

from ..protocol import CAMERAS as CAMS
from ..protocol import TASKS

INPUTS = ("observation.npz", "prediction.npz", "cameras.json", "scene.npz")
VERSION = "aloha_tilt10_armv2_solver_lr030_dual_seed_v1"


def hashes(folder):
    return {n: hashlib.sha256((Path(folder) / n).read_bytes()).hexdigest() for n in INPUTS}


def validate_inputs(folder, task):
    folder = Path(folder)
    if task not in TASKS:
        raise ValueError("Unknown task: " + str(task))
    with np.load(folder / "observation.npz", allow_pickle=False) as z:
        q = z["qpos"].copy()
        names = z["state_names"].tolist()
    assert q.shape == (16,) and len(names) == 16 and len(set(names)) == 16
    assert np.isfinite(q).all()
    with np.load(folder / "prediction.npz", allow_pickle=False) as z:
        pred = z["ccm_native"]
        times = z["times"]
        assert pred.shape == (9, 3, 240, 320, 3) and pred.dtype == np.uint8, (
            pred.shape,
            str(pred.dtype),
        )
        assert times.shape == (9,) and np.allclose(times, np.arange(9) * 4 / 15, atol=1e-7)
    cams = json.loads((folder / "cameras.json").read_text())
    assert set(cams) == set(CAMS), list(cams)
    for c in cams.values():
        K = np.asarray(c["K"])
        C = np.asarray(c["C"])
        assert K.shape == (3, 3) and C.shape == (4, 4)
        assert np.isfinite(K).all() and np.isfinite(C).all()
        assert K[0, 0] > 0 and K[1, 1] > 0 and abs(np.linalg.det(C[:3, :3])) > 0.99
        assert np.allclose(C[3], [0, 0, 0, 1])
    assert (folder / "scene.npz").is_file()
    return q, names, hashes(folder)


def validate_actions(folder, q0, names):
    with np.load(Path(folder) / "actions.npz", allow_pickle=False) as z:
        q = z["q_init"]
        actions = z["actions"]
        delta = z["delta_q"]
        assert q.shape == (9, 16) and actions.shape == (9, 14) and delta.shape == (8, 16)
        assert z["state_names"].tolist() == names and np.array_equal(q[0], q0)
        assert np.isfinite(q).all() and np.isfinite(actions).all()
        assert np.allclose(q[1:], q0 + np.cumsum(delta, axis=0), atol=1e-8)
        assert (actions[:, [6, 13]] >= 0).all() and (actions[:, [6, 13]] <= 1).all()
        assert np.allclose(z["times"], np.arange(9) * 4 / 15, atol=1e-7)
    return dict(
        passed=True,
        state_shape=[9, 16],
        action_shape=[9, 14],
        q0_exact=True,
        action_type="absolute joint targets; arms rad, grippers normalized [0,1]",
        canonical="arm-per-axis-r-split-v2",
        cameras="tilt10_55 wrist, frozen head camera",
    )
