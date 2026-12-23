"""Adjust approach and grasp timing from predictions and proprioception."""

import copy

import numpy as np
from scipy.spatial.transform import Rotation


class ArmKinematics:
    def __init__(self, robot, side):
        tag = ("left", "right")[side]
        ent = getattr(robot, tag + "_entity")
        self.pin = ent.create_pinocchio_model()
        self.q = ent.get_qpos().copy()
        self.root = ent.get_pose().to_transformation_matrix()
        self.indices = []
        self.limits = []
        offset = 0
        table = {}
        for j in ent.get_active_joints():
            table[j.name] = offset
            offset += j.get_dof()
        for j in getattr(robot, tag + "_arm_joints"):
            self.indices.append(table[j.name])
            self.limits.append(j.get_limits()[0])
        ee = getattr(robot, tag + "_ee").child_link
        self.link = [x.name for x in ent.get_links()].index(ee.name)
        self.limits = np.asarray(self.limits)
        self.initial_fk_error = float(
            abs(self.fk(self.q[self.indices]) - ee.entity_pose.to_transformation_matrix()).max()
        )
        assert self.initial_fk_error < 3e-6, self.initial_fk_error

    def fk(self, arm):
        q = self.q.copy()
        q[self.indices] = arm
        self.pin.compute_forward_kinematics(q)
        return self.root @ self.pin.get_link_pose(self.link).to_transformation_matrix()

    def tcp(self, arm):
        m = self.fk(arm)
        return m[:3, 3] + m[:3, :3] @ np.array([0.12, 0, 0])

    def lower(self, arm, distance):
        origin = self.fk(arm)
        target = origin.copy()
        target[2, 3] -= distance
        q = np.array(arm, float).copy()

        def error(m):
            return np.r_[
                target[:3, 3] - m[:3, 3],
                0.15 * Rotation.from_matrix(target[:3, :3] @ m[:3, :3].T).as_rotvec(),
            ]

        for it in range(35):
            m = self.fk(q)
            e = error(m)
            if np.linalg.norm(e) < 2e-5:
                break
            cols = []
            for j in range(6):
                x = q.copy()
                x[j] += 2e-4
                n = self.fk(x)
                cols.append(
                    np.r_[
                        (n[:3, 3] - m[:3, 3]) / 2e-4,
                        0.15 * Rotation.from_matrix(n[:3, :3] @ m[:3, :3].T).as_rotvec() / 2e-4,
                    ]
                )
            J = np.stack(cols, 1)
            dq = J.T @ np.linalg.solve(J @ J.T + np.eye(6) * 1e-6, e)
            q = np.clip(q + np.clip(dq, -0.06, 0.06), self.limits[:, 0], self.limits[:, 1])
        m = self.fk(q)
        pe = float(np.linalg.norm(m[:3, 3] - target[:3, 3]))
        re = float(np.linalg.norm(Rotation.from_matrix(m[:3, :3] @ target[:3, :3].T).as_rotvec()))
        delta = float(abs(q - arm).max())
        return q, dict(
            position_error_m=pe,
            orientation_error_rad=re,
            max_joint_delta_rad=delta,
            accepted=pe < 0.0005 and re < 0.005 and delta < 0.40,
            planned_world_delta_m=(m[:3, 3] - origin[:3, 3]).tolist(),
        )


class GraspPlan:
    def __init__(self, variant, kin, arms, grips, dt):
        assert variant in ("native", "low10")
        self.cfg = dict(
            close_wait=variant != "native",
            depth_m=0.010 if variant == "low10" else 0.0,
            full_low=True,
            latch=True,
            release_guard=False,
        )
        self.kin = kin
        self.arms = arms
        self.grips = grips
        self.dt = dt
        self.variant = variant
        self.latch = np.zeros(2, bool)
        self.peak = np.zeros(2)
        self.hold_age = np.zeros(2)
        self.open_age = np.zeros(2)
        self.attempts = np.zeros(2, int)
        self.events = []

    def candidates(self, dense):
        result = []
        samples = np.unique(
            np.r_[0, np.arange(0, len(dense), max(1, round(0.04 / self.dt))), len(dense) - 1]
        )
        for side in range(2):
            if self.latch[side] or self.attempts[side] >= 2:
                continue
            g = dense[samples, self.grips[side]]
            peak = max(self.peak[side], float(g[0]))
            closing = (g < 0.90) & (peak - g >= 0.12)
            sustained = np.convolve(closing.astype(int), np.ones(3, dtype=int), "same") >= 3
            closed = np.flatnonzero(closing & sustained)
            if not len(closed):
                continue
            tcp = np.asarray([self.kin[side].tcp(dense[k, self.arms[side]]) for k in samples])
            movement = float(np.linalg.norm(tcp - tcp[0], axis=1).max())
            if movement < 0.015:
                continue
            first = int(samples[closed[0]])
            window = (
                (samples >= max(0, first - round(0.4 / self.dt)))
                & (samples <= min(len(dense) - 1, first + round(0.6 / self.dt)))
                & (g < 0.90)
                & (peak - g >= 0.12)
            )
            if self.cfg.get("full_low"):
                window = (samples >= first) & (g < 0.90) & (peak - g >= 0.12)
            ii = np.flatnonzero(window)
            best = int(ii[np.argmin(tcp[ii, 2])])
            index = int(samples[best])
            # A bounded local low point around predicted closure, not a fixed chunk number.
            result.append(
                dict(
                    side=side,
                    index=index,
                    first_close_index=first,
                    planned_tcp=tcp[best].tolist(),
                    movement_m=movement,
                    raw=float(dense[index, self.grips[side]]),
                )
            )
        return sorted(result, key=lambda x: x["index"])

    def apply(self, dense, cycle):
        original = np.asarray(dense, float).copy()
        if not self.cfg["close_wait"]:
            return original, dict(
                variant=self.variant,
                events=[],
                original_arm_waypoints_exact=True,
                inserted_seconds=0.0,
                phase=["prediction"] * len(original),
                source_index=list(range(len(original))),
            )
        candidates = self.candidates(original)
        byindex = {}
        for c in candidates:
            byindex.setdefault(c["index"], []).append(c)
        commands = []
        phases = []
        indices = []

        def append(command, phase, idx, raw=None):
            c = command.copy()
            if raw is not None:
                for side in range(2):
                    self.peak[side] = max(self.peak[side], float(raw[self.grips[side]]))
                    if self.latch[side]:
                        self.hold_age[side] += self.dt
                        threshold = 0.97 if self.cfg["release_guard"] else 0.80
                        requested = (
                            raw[self.grips[side]] >= threshold and self.hold_age[side] >= 1.2
                        )
                        self.open_age[side] = self.open_age[side] + self.dt if requested else 0.0
                        if self.open_age[side] >= 0.20:
                            self.latch[side] = False
                            self.peak[side] = float(raw[self.grips[side]])
                            self.events.append(
                                dict(
                                    event="release_requested",
                                    cycle=cycle,
                                    index=idx,
                                    side=side,
                                    raw=float(raw[self.grips[side]]),
                                    hold_seconds=float(self.hold_age[side]),
                                )
                            )
                        else:
                            c[self.grips[side]] = 0.0
            commands.append(c)
            phases.append(phase)
            indices.append(idx)

        for idx, raw in enumerate(original):
            append(raw, "prediction", idx, raw)
            if idx not in byindex:
                continue
            triggers = byindex[idx]
            down = commands[-1].copy()
            origin = down.copy()
            accepted = []
            for trigger in triggers:
                side = trigger["side"]
                self.attempts[side] += 1
                entry = dict(
                    event="grasp_wait", cycle=cycle, **trigger, depth_m=self.cfg["depth_m"]
                )
                if True:
                    arm, audit = self.kin[side].lower(down[self.arms[side]], 0.010)
                    entry["ik"] = audit
                    if audit["accepted"]:
                        down[self.arms[side]] = (
                            arm if self.cfg["depth_m"] else down[self.arms[side]]
                        )
                        accepted.append(side)
                self.events.append(entry)
            # Smooth bounded extra approach. Non-acting arms stay at their predicted pose.
            if accepted:
                for k in range(1, round(0.5 / self.dt) + 1):
                    t = k / round(0.5 / self.dt)
                    s = 10 * t**3 - 15 * t**4 + 6 * t**5
                    append(origin + s * (down - origin), "extra_descent", idx)
            start = down.copy()
            for k in range(1, round(0.7 / self.dt) + 1):
                c = down.copy()
                progress = min(1.0, k * self.dt / 0.4)
                for trigger in triggers:
                    side = trigger["side"]
                    c[self.grips[side]] = start[self.grips[side]] * (1 - progress)
                append(c, "close_wait", idx)
            for trigger in triggers:
                side = trigger["side"]
                self.latch[side] = self.cfg.get("latch", True)
                self.hold_age[side] = 0.7
                self.open_age[side] = 0.0
            if accepted:
                for k in range(1, round(0.35 / self.dt) + 1):
                    t = k / round(0.35 / self.dt)
                    s = 10 * t**3 - 15 * t**4 + 6 * t**5
                    c = down + s * (origin - down)
                    for trigger in triggers:
                        c[self.grips[trigger["side"]]] = 0.0
                    append(c, "closed_lift_to_prediction", idx)
        array = np.asarray(commands)
        mask = np.asarray(phases) == "prediction"
        ai = np.r_[self.arms[0], self.arms[1]]
        assert np.array_equal(array[mask][:, ai], original[:, ai])
        assert np.max(np.abs(array[:, self.grips])) <= 1.00001
        return array, dict(
            variant=self.variant,
            events=self.events.copy(),
            original_arm_waypoints_exact=True,
            inserted_seconds=(len(array) - len(original)) * self.dt,
            depth_only_at_recorded_events=True,
            no_object_or_contact_input=True,
            phase=phases,
            source_index=indices,
        )


class FilteredPlan(GraspPlan):
    def candidates(self, dense):
        return [e for e in super().candidates(dense) if (e["index"], e["side"]) not in self.omitted]


def snapshot(state):
    clone = copy.copy(state)
    for name in ("latch", "peak", "hold_age", "open_age", "attempts"):
        setattr(clone, name, getattr(state, name).copy())
    clone.events = list(state.events)
    return clone


class GuardedGrasp:
    def __init__(self, variant, kin, arms, grips, dt):
        self.state = FilteredPlan(variant, kin, arms, grips, dt)
        self.state.omitted = set()

    def prepare(self, dense, cycle):
        self.original = dense
        self.cycle = cycle
        self.start = snapshot(self.state)
        self.omitted = set()
        self.reviewed = set()
        self.decisions = []
        return self._plan()

    def _plan(self):
        self.state = snapshot(self.start)
        self.state.omitted = self.omitted.copy()
        self.targets, self.audit = self.state.apply(self.original, self.cycle)
        self.triggers = {}
        source = np.asarray(self.audit["source_index"])
        prediction = np.asarray(self.audit["phase"]) == "prediction"
        for ev in self.state.events[len(self.start.events) :]:
            if ev["event"] != "grasp_wait":
                continue
            indices = np.flatnonzero(prediction & (source == ev["index"]))
            assert len(indices) == 1
            self.triggers.setdefault(int(indices[0]), []).append((ev["index"], ev["side"]))
        return self.targets

    def review(self, index, mode):
        events = [key for key in self.triggers.get(index, []) if key not in self.reviewed]
        if not events:
            return None
        self.reviewed.update(events)
        blocked = [key for key in events if mode[key[1]] == 2]
        self.decisions.extend(
            dict(index=k, side=s, mode_before=int(mode[s]), veto=(k, s) in blocked)
            for k, s in events
        )
        if not blocked:
            return None
        self.omitted.update(blocked)
        prior = self.targets
        revised = self._plan()
        # The decision is made before sending the event's original waypoint; prior commands/velocities remain legal.
        assert np.array_equal(prior[: index + 1], revised[: index + 1])
        return revised

    def report(self):
        return dict(
            self.audit, added=len(self.targets) - len(self.original), hold_vetoes=self.decisions
        )
