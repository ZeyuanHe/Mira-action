"""Read 14 action targets from the fitted arm and finger coordinates."""

import numpy as np


def aloha_indices(names):
    names = list(names)
    arms = [names.index(f"{side}_joint_{j}") for side in ["left", "right"] for j in range(1, 7)]
    controls = list(range(6)) + list(range(7, 13))
    fingers = [
        [i for i, n in enumerate(names) if n.startswith(side + "_gripper_")]
        for side in ["left", "right"]
    ]
    if any(len(x) != 2 for x in fingers):
        raise ValueError("expected two physical fingers per arm")
    return arms, controls, fingers


def states_to_actions(states, names, gripper_scale=(-0.01, 0.045)):
    q = np.asarray(states, dtype=float)
    if q.ndim != 2 or q.shape[1] != len(names) or not np.isfinite(q).all():
        raise ValueError("invalid state path")
    pi, ai, fi = aloha_indices(names)
    out = np.zeros((len(q), 14))
    out[:, ai] = q[:, pi]
    low, high = gripper_scale
    for ids, j in zip(fi, [6, 13]):
        out[:, j] = np.clip((q[:, ids].mean(1) - low) / (high - low), 0, 1)
    return out


def supported_actions(q, names, support, threshold=3):
    q = np.asarray(q, dtype=float)
    raw = states_to_actions(q, names)
    out = raw.copy()
    pi, ai, groups = aloha_indices(names)
    rows = []
    for t in range(1, len(q)):
        counts = np.asarray(support[t], dtype=float)
        assert counts.shape == (4,) and np.isfinite(counts).all() and (counts >= 0).all()
        for side, ids, j, offset in zip(["left", "right"], groups, [6, 13], [0, 2]):
            seen = counts[offset : offset + 2] >= threshold
            if seen.any():
                weights = counts[offset : offset + 2][seen]
                aperture = float(np.average(q[t, np.asarray(ids)[seen]], weights=weights))
                value = float(np.clip((aperture + 0.01) / 0.055, 0, 1))
                reason = "support_weighted_visible_fingers" if seen.all() else "one_visible_finger"
            else:
                value = float(out[t - 1, j])
                reason = "neither_visible_keep_previous_command"
            out[t, j] = value
            rows.append(
                dict(
                    node=t,
                    side=side,
                    support=counts[offset : offset + 2].tolist(),
                    used_fingers=seen.tolist(),
                    source=reason,
                    mean_action=float(raw[t, j]),
                    readout_action=value,
                )
            )
    assert np.array_equal(out[:, ai], raw[:, ai]) and np.array_equal(out[0], raw[0])
    return out, dict(
        version="candidate_support_weighted_v1",
        threshold=threshold,
        geometry_unchanged=True,
        arm_actions_unchanged=True,
        q0_action_unchanged=True,
        future_gt_joints_used=False,
        future_gt_gripper_controls_used=False,
        confidence="canonical correspondence support, not GT link segmentation",
        rows=rows,
    )
