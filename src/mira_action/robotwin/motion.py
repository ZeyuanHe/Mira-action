"""Command continuity at the boundary of consecutive predictions."""

import hashlib

import numpy as np
from scipy.interpolate import make_interp_spline


def dense_audit(dense, dt, vmax, amax, bounds, terminal_stop=True, initial_velocity=None):
    q = np.asarray(dense)
    v = np.diff(q, axis=0) / dt
    initial = np.zeros(q.shape[1]) if initial_velocity is None else np.asarray(initial_velocity)
    a = np.diff(np.vstack((initial[None], v, np.zeros((1, q.shape[1])))), axis=0) / dt
    if not terminal_stop:
        a = a[:-1]
    pos = float(max(0.0, np.max(bounds[:, 0] - q), np.max(q - bounds[:, 1])))
    vr = float(np.max(np.abs(v) / vmax)) if len(v) else 0.0
    ar = float(np.max(np.abs(a) / amax))
    return dict(
        passed=bool(np.isfinite(q).all() and pos <= 1e-8 and vr <= 1 + 1e-8 and ar <= 1 + 1e-8),
        position_violation=pos,
        velocity_ratio=vr,
        acceleration_ratio=ar,
        start_stop_acceleration_checked=terminal_stop,
        command_sha256=hashlib.sha256(np.ascontiguousarray(q).tobytes()).hexdigest(),
    )


def quintic(start, velocity, acceleration, end, seconds, times):
    c0 = np.asarray(start)
    c1 = np.asarray(velocity) * seconds
    c2 = np.asarray(acceleration) * seconds**2 / 2
    delta = np.asarray(end) - c0
    c3 = 10 * delta - 6 * c1 - 3 * c2
    c4 = -15 * delta + 8 * c1 + 3 * c2
    c5 = 6 * delta - 3 * c1 - c2
    u = np.asarray(times)[:, None] / seconds
    return c0 + u * (c1 + u * (c2 + u * (c3 + u * (c4 + u * c5))))


def boundary_targets(
    states,
    frame_times,
    dt,
    vmax,
    amax,
    bounds,
    position,
    velocity,
    acceleration,
    *,
    measured_state=None,
):
    q = np.asarray(states, dtype=float)
    times = np.asarray(frame_times, dtype=float)
    times = times - times[0]
    pos = np.asarray(position)
    vel = np.asarray(velocity)
    acc = np.asarray(acceleration)
    if len(q) < 2 or times.shape != (len(q),) or np.any(np.diff(times) <= 0):
        raise ValueError("invalid path timing")
    # Measurement anchors the fit; the previous command only anchors the connector.
    if measured_state is not None and not np.array_equal(q[0], np.asarray(measured_state)):
        raise ValueError("trajectory anchor differs from measured q0")
    if not all(np.isfinite(x).all() for x in (q, pos, vel, acc)):
        raise ValueError("nonfinite boundary")
    if np.max(np.maximum(bounds[:, 0] - q, q - bounds[:, 1])) > 1e-8:
        raise ValueError("out of bound path nodes")
    if np.max(np.abs(vel) / vmax) > 1 + 1e-8 or np.max(np.abs(acc) / amax) > 1 + 1e-8:
        raise ValueError("invalid previous command derivatives")
    span = max(
        0.05, float(np.max(np.abs(pos - q[0]) / vmax)) * 2, float(np.max(np.abs(vel) / amax)) * 2
    )
    ticks = max(2, int(np.ceil(span / dt)))
    scale = 1.0
    fallback = False
    for attempt in range(24):
        segments = np.maximum(1, np.ceil(np.diff(times) * scale / dt).astype(int))
        nodes = np.r_[0, np.cumsum(segments)]
        physical = nodes * dt
        sample = np.arange(nodes[-1] + 1) * dt
        if fallback:
            path = np.vstack(
                [
                    quintic(
                        q[i],
                        np.zeros(q.shape[1]),
                        np.zeros(q.shape[1]),
                        q[i + 1],
                        segments[i] * dt,
                        np.arange(segments[i]) * dt,
                    )
                    for i in range(len(q) - 1)
                ]
                + [q[-1:]]
            )
        else:
            curve = make_interp_spline(
                physical,
                q,
                k=5,
                bc_type=(
                    [(1, np.zeros(q.shape[1])), (2, np.zeros(q.shape[1]))],
                    [(1, np.zeros(q.shape[1])), (2, np.zeros(q.shape[1]))],
                ),
            )
            path = curve(sample)
            if np.max(np.maximum(bounds[:, 0] - path, path - bounds[:, 1])) > 1e-8:
                fallback = True
                continue
        connector = quintic(pos, vel, acc, q[0], ticks * dt, np.arange(ticks) * dt)
        dense = np.vstack((connector, path))
        audit = dense_audit(dense, dt, vmax, amax, bounds, initial_velocity=vel)
        if audit["passed"]:
            np.testing.assert_allclose(dense[ticks + nodes], q, atol=1e-10, rtol=0)
            return dense, dict(
                anchor_source="measured_state" if measured_state is not None else "path_start",
                anchor_q=q[0].tolist(),
                command_start=pos.tolist(),
                command_to_anchor_delta=(pos - q[0]).tolist(),
                node_ticks=(ticks + nodes).tolist(),
                connector_ticks=ticks,
                connector_seconds=ticks * dt,
                time_scale=scale,
                ticks_per_frame=None,
                interpolation="quintic_boundary_and_"
                + ("piecewise_quintic" if fallback else "quintic_spline"),
                dense_audit=audit,
                previous_velocity=vel.tolist(),
                previous_acceleration=acc.tolist(),
                zero_endpoint_velocity=True,
                executed_joint_limit_clip=0.0,
            )
        if audit["position_violation"] > 1e-8:
            # Retiming cannot repair a boundary state whose momentum overshoots limits.
            raise ValueError("boundary connector violates position limits")
        ratio = max(
            1.15, audit["velocity_ratio"] * 1.02, np.sqrt(audit["acceleration_ratio"]) * 1.02
        )
        scale *= ratio
        ticks = int(np.ceil(ticks * ratio))
    raise ValueError("boundary connection failed command constraints")
