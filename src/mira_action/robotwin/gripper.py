"""Position control and encoder feedback used by the solver."""

import numpy as np

DEFAULT = dict(
    arm_stationary_rad_s=0.03,
    close_intent_drop=0.12,
    settle_s=0.12,
    stable_request_per_s=0.04,
    probe_cap_m=0.008,
    probe_fraction=0.4,
    probe_rate_m_s=0.01,
    blocked_gap_m=0.001,
    strong_blocked_gap_m=0.002,
    strong_blocked_speed_m_s=0.004,
    blocked_speed_m_s=0.002,
    blocked_confirm_s=0.06,
    obstruction_settle_s=0.12,
    lower_limit_margin_m=0.001,
    hold_close_rate_m_s=0.08,
    release_rise=0.12,
    release_entry_rise=0.08,
    release_min_opening=0.8,
    release_s=0.08,
    release_rate_m_s=0.04,
    release_clearance_m=0.002,
    release_wait_max_s=1.20,
    probe_timeout_s=0.85,
    physical_lower_m=None,
)


class GripperLogic:
    def __init__(self, initial, dt, scales, policy="proprio", config=None):
        self.dt = float(dt)
        self.scales = np.asarray(scales, float)
        self.policy = policy
        self.cfg = dict(DEFAULT)
        self.cfg.update(config or {})
        self.physical_lower = np.asarray(
            self.cfg["physical_lower_m"]
            if self.cfg["physical_lower_m"] is not None
            else self.scales[:, 0],
            float,
        )
        self.prev = np.asarray(initial, float).copy()
        self.peak = self.prev.copy()
        self.trough = self.prev.copy()
        self.entry = self.prev.copy()
        self.mode = np.zeros(2, int)
        self.armed = np.zeros(2, bool)
        self.stable = np.zeros(2)
        self.arm_stable = np.zeros(2)
        self.blocked = np.zeros(2)
        self.bias = np.zeros(2)
        self.age = np.zeros(2)
        self.attempted = np.zeros(2, bool)
        self.open_s = np.zeros(2)
        self.releasing = np.zeros(2, bool)
        self.open_latch = np.zeros(2, bool)
        self.release_age = np.zeros(2)
        self.release_start = np.zeros(2)
        self.release_cmd = np.zeros(2)
        self.release_peak = self.prev.copy()
        self.clear_s = np.zeros(2)
        self.last_cmd = self.target(self.prev)
        self.events = []
        self.tick = 0
        self.trace = {}
        self.confirm_grace = np.zeros(2, bool)

    def target(self, x):
        return self.scales[:, 0] + np.asarray(x) * (self.scales[:, 1] - self.scales[:, 0])

    def normalized(self, x):
        return np.clip((x - self.scales[:, 0]) / (self.scales[:, 1] - self.scales[:, 0]), 0, 1)

    def step(self, desired, opening_m, speed_m_s, arm_speed_rad_s):
        raw = np.clip(np.asarray(desired, float), 0, 1)
        actual = np.asarray(opening_m, float)
        speed = np.asarray(speed_m_s, float)
        arm_speed = np.asarray(arm_speed_rad_s, float)
        assert all(
            x.shape == (2,) and np.isfinite(x).all() for x in [raw, actual, speed, arm_speed]
        )
        target = self.target(raw)
        cmd = target.copy()
        c = self.cfg
        old = self.mode.copy()
        self.confirm_grace[:] = False
        # Compare with the command that was actually sent on the preceding tick.
        gap = actual - self.last_cmd
        evidence = (
            (gap > c["blocked_gap_m"])
            & (np.abs(speed) < c["blocked_speed_m_s"])
            & (actual > self.physical_lower + c["lower_limit_margin_m"])
        )
        if self.policy == "position":
            self.last_cmd = cmd.copy()
            self.prev = raw.copy()
            self.tick += 1
            self.trace = dict(
                raw_desired=raw.copy(),
                assisted_desired=raw.copy(),
                measured_opening_m=actual.copy(),
                measured_speed_m_s=speed.copy(),
                arm_speed_rad_s=arm_speed.copy(),
                command_gap_m=gap.copy(),
                inferred_blocked=np.zeros(2, bool),
                control_mode=self.mode.copy(),
                closure_bias_m=self.bias.copy(),
                release_smoothing=self.releasing.copy(),
            )
            return raw.copy(), np.zeros(2, bool)
        assert self.policy == "proprio"
        for s, g in enumerate(raw):
            self.peak[s] = max(self.peak[s], g)
            if self.peak[s] - g >= 0.02:
                self.armed[s] = True
            # Preserve a completed opening through small predicted-opening jitter.
            # Only current requested opening and command history are used.
            guard = self.open_latch[s] and max(self.release_peak[s], g) - g < self.cfg.get(
                "post_release_rearm_drop", 0.0
            )
            if guard:
                self.armed[s] = False
                self.blocked[s] = 0.0
                self.attempted[s] = False
                self.mode[s] = 0
                self.bias[s] = 0.0
            if self.armed[s]:
                self.trough[s] = min(self.trough[s], g)
            stationary = arm_speed[s] < c["arm_stationary_rad_s"]
            self.stable[s] = (
                self.stable[s] + self.dt
                if abs(g - self.prev[s]) < c["stable_request_per_s"] * self.dt
                else 0.0
            )
            self.arm_stable[s] = self.arm_stable[s] + self.dt if stationary else 0.0
            settled = (
                self.stable[s] >= c["obstruction_settle_s"]
                and self.arm_stable[s] >= c["obstruction_settle_s"]
            )
            # Large lag is measured against the CCM opening, excluding our own probe bias.
            strong = (
                actual[s] - target[s] >= c["strong_blocked_gap_m"]
                and abs(speed[s]) < c["strong_blocked_speed_m_s"]
                and actual[s] > self.physical_lower[s] + c["lower_limit_margin_m"]
            )
            self.blocked[s] = (
                self.blocked[s] + self.dt
                if self.armed[s] and ((evidence[s] and settled) or strong)
                else 0.0
            )
            opening = (
                self.armed[s]
                and g >= c["release_min_opening"]
                and g - self.trough[s] >= c["release_rise"]
                and (g - self.entry[s] >= c["release_entry_rise"] or g >= 0.95)
                and target[s] - actual[s] > 0.002
            )
            self.open_s[s] = self.open_s[s] + self.dt if opening else 0.0
            reason = None
            if self.open_s[s] >= c["release_s"]:
                self.armed[s] = False
                self.mode[s] = 0
                self.bias[s] = 0.0
                self.peak[s] = g
                self.trough[s] = g
                self.attempted[s] = False
                self.blocked[s] = 0.0
                self.releasing[s] = old[s] > 0
                self.open_latch[s] = old[s] > 0
                self.release_age[s] = 0.0
                self.release_start[s] = actual[s]
                self.release_cmd[s] = actual[s]
                self.release_peak[s] = g
                self.clear_s[s] = 0.0
                reason = "sustained_requested_opening"
            elif self.armed[s] and self.blocked[s] >= c["blocked_confirm_s"] and self.mode[s] != 2:
                self.mode[s] = 2
                self.entry[s] = g if old[s] == 0 else self.entry[s]
                self.age[s] = 0.0
                self.bias[s] = max(self.bias[s], max(0.0, target[s] - self.last_cmd[s]))
                reason = "inferred_closure_obstruction"
            elif (
                self.mode[s] == 0
                and self.armed[s]
                and not self.attempted[s]
                and self.peak[s] - g >= c["close_intent_drop"]
                and (g - self.trough[s] < 0.05 or g < c["release_min_opening"])
                and self.stable[s] >= c["settle_s"]
                and stationary
            ):
                self.mode[s] = 1
                self.entry[s] = g
                self.age[s] = 0.0
                self.attempted[s] = True
                reason = "settled_closing_small_probe"
            if self.mode[s] == 1:
                self.age[s] += self.dt
                excursion = max(0.0, self.peak[s] - self.entry[s]) * (
                    self.scales[s, 1] - self.scales[s, 0]
                )
                probe_cap = min(c["probe_cap_m"], c["probe_fraction"] * excursion)
                self.bias[s] = min(probe_cap, self.bias[s] + c["probe_rate_m_s"] * self.dt)
                if self.age[s] >= c["probe_timeout_s"]:
                    # At the original probe deadline, keep the already capped command
                    # briefly only while the stable close request is still tracking.
                    # No extra displacement, force or relaxed hold-confirmation test.
                    pending = (
                        c.get("probe_confirm_grace", False)
                        and settled
                        and not opening
                        and self.armed[s]
                        and self.bias[s] >= probe_cap
                        and probe_cap > 0.0
                        and gap[s] > c["blocked_gap_m"]
                        and actual[s] > self.physical_lower[s] + c["lower_limit_margin_m"]
                        and -c["strong_blocked_speed_m_s"] < speed[s] <= 0.0
                        and self.age[s] < c["probe_timeout_s"] + c["obstruction_settle_s"]
                    )
                    if pending:
                        self.confirm_grace[s] = True
                    else:
                        self.mode[s] = 0
                        self.bias[s] = 0.0
                        reason = "probe_without_obstruction_timeout"
            elif self.mode[s] == 2:
                self.age[s] += self.dt
                self.bias[s] = min(
                    target[s] - self.scales[s, 0], self.bias[s] + c["hold_close_rate_m_s"] * self.dt
                )
            cmd[s] = max(self.scales[s, 0], target[s] - self.bias[s])
            if self.open_latch[s]:
                self.release_peak[s] = max(self.release_peak[s], g)
                if not self.releasing[s] and self.release_peak[s] - g >= max(
                    0.04, self.cfg.get("post_release_rearm_drop", 0.0)
                ):
                    self.open_latch[s] = False
            if self.releasing[s]:
                self.release_age[s] += self.dt
                self.release_cmd[s] = min(
                    self.scales[s, 1], self.release_cmd[s] + c["release_rate_m_s"] * self.dt
                )
                clear = actual[s] >= self.scales[s, 1] - c["release_clearance_m"]
                self.clear_s[s] = self.clear_s[s] + self.dt if clear else 0.0
                if self.clear_s[s] >= 0.04 or self.release_age[s] >= c["release_wait_max_s"]:
                    self.releasing[s] = False
                cmd[s] = self.release_cmd[s]
            elif self.open_latch[s]:
                cmd[s] = self.scales[s, 1]
            if self.mode[s] != old[s] or reason == "sustained_requested_opening":
                self.events.append(
                    dict(
                        tick=self.tick,
                        seconds=self.tick * self.dt,
                        side=s,
                        old_mode=int(old[s]),
                        mode=int(self.mode[s]),
                        reason=reason,
                        raw=float(g),
                        actual_m=float(actual[s]),
                        prior_command_gap_m=float(gap[s]),
                    )
                )
        self.last_cmd = cmd.copy()
        self.prev = raw.copy()
        self.tick += 1
        out = self.normalized(cmd)
        self.trace = dict(
            raw_desired=raw.copy(),
            assisted_desired=out.copy(),
            measured_opening_m=actual.copy(),
            measured_speed_m_s=speed.copy(),
            arm_speed_rad_s=arm_speed.copy(),
            command_gap_m=gap.copy(),
            inferred_blocked=evidence.copy(),
            control_mode=self.mode.copy(),
            closure_bias_m=self.bias.copy(),
            release_smoothing=self.releasing.copy(),
        )
        return out, self.mode == 2


def arm_indices(robot):

    result = []
    evidence = []
    for side in ("left", "right"):
        entity = getattr(robot, side + "_entity")
        offset = 0
        mapping = {}
        for joint in entity.get_active_joints():
            mapping[joint.get_name()] = list(range(offset, offset + joint.get_dof()))
            offset += joint.get_dof()
        names = [j.get_name() for j in getattr(robot, side + "_arm_joints")]
        other = "right" if side == "left" else "left"
        if getattr(robot, other + "_entity") is entity:
            names += [j.get_name() for j in getattr(robot, other + "_arm_joints")]
        assert names and len(names) == len(set(names))
        selected = [i for name in names for i in mapping[name]]
        forbidden = {
            j.get_name()
            for s in ("left", "right")
            if getattr(robot, s + "_entity") is entity
            for j, _, _ in getattr(robot, s + "_gripper")
        }
        assert not set(names) & forbidden
        result.append(selected)
        evidence.append(
            dict(
                side=side,
                mode="all_arms_only",
                names=names,
                indices=selected,
                excluded_gripper_names=sorted(forbidden),
            )
        )
    return result, evidence


class BaseGripRule:
    def __init__(self, robot, initial, dt, policy="proprio", config=None):
        self.robot = robot
        self.dt = float(dt)
        self.entries = []
        scales = [getattr(robot, s + "_gripper_scale") for s in ["left", "right"]]
        self.initial_command = np.asarray(initial, float).copy()
        self.primary = []
        self.scales = np.asarray(scales, float)
        self.policy = policy
        self.previous_actual = None
        self.filtered_velocity = np.zeros(2)
        self.trace = {}
        self.arm_indices = []
        for si, side in enumerate(["left", "right"]):
            entity = getattr(robot, side + "_entity")
            offset = 0
            indices = {}
            for joint in entity.get_active_joints():
                indices[joint.get_name()] = offset
                offset += joint.get_dof()
            finger_indices = []
            for joint, mult, bias in getattr(robot, side + "_gripper"):
                name = joint.get_name()
                assert joint.get_dof() == 1 and mult != 0
                finger_indices.append(indices[name])
                self.entries.append(
                    dict(
                        side=si,
                        entity=entity,
                        joint=joint,
                        index=indices[name],
                        name=name,
                        mult=mult,
                        bias=bias,
                        stiffness=joint.get_stiffness(),
                        damping=joint.get_damping(),
                        native_limit=joint.get_force_limit(),
                    )
                )
            self.arm_indices.append([i for i in range(offset) if i not in finger_indices])
            e = next(e for e in self.entries if e["side"] == si)
            limits = sorted((np.asarray(e["joint"].get_limits()[0]) - e["bias"]) / e["mult"])
            self.primary.append(
                dict(
                    side=si,
                    entity=entity,
                    index=e["index"],
                    name=e["name"],
                    mult=e["mult"],
                    bias=e["bias"],
                    physical_limits=list(map(float, limits)),
                )
            )
        cfg = dict(config or {})
        cfg["physical_lower_m"] = [e["physical_limits"][0] for e in self.primary]
        self.logic = GripperLogic(initial, dt, scales, policy, cfg)
        self.events = self.logic.events
        self.releasing = self.logic.releasing

    def step(self, desired):
        # Read the actuated joint encoder. Robot.get_*_gripper_val is a COMMAND cache.
        actual = np.asarray(
            [(e["entity"].get_qpos()[e["index"]] - e["bias"]) / e["mult"] for e in self.primary],
            float,
        )
        reported = (actual - self.scales[:, 0]) / (self.scales[:, 1] - self.scales[:, 0])
        velocity = (
            np.zeros(2)
            if self.previous_actual is None
            else (actual - self.previous_actual) / self.dt
        )
        self.previous_actual = actual.copy()
        alpha = self.dt / (0.01 + self.dt)
        self.filtered_velocity += alpha * (velocity - self.filtered_velocity)
        arm = []
        for si, side in enumerate(["left", "right"]):
            qvel = np.asarray(getattr(self.robot, side + "_entity").get_qvel())
            arm.append(float(np.max(np.abs(qvel[self.arm_indices[si]]))))
        cmd, mode = self.logic.step(desired, actual, self.filtered_velocity, np.asarray(arm))
        self.trace = self.logic.trace
        self.trace["reported_gripper_scalar"] = reported.copy()
        self.trace["unfiltered_opening_speed_m_s"] = velocity.copy()
        return cmd, mode

    def apply(self):
        soft = self.logic.releasing | self.logic.open_latch
        for e in self.entries:
            release = soft[e["side"]] and self.policy != "position"
            e["joint"].set_drive_property(
                stiffness=200.0 if release else e["stiffness"],
                damping=20.0 if release else e["damping"],
                force_limit=1.0 if release else min(100.0, e["native_limit"]),
            )
        # Zero additional external force; native motor drive remains active.
        return np.zeros(len(self.entries))

    def spec(self):
        return dict(
            version="proprio-v17" if self.policy == "proprio" else "position-only-v1",
            policy=self.policy,
            control_inputs=[
                "solver requested scalar opening",
                "current scalar gripper readback",
                "velocity derived from scalar readback",
                "current arm joint velocity",
                "past commands",
            ],
            simulator_contacts=False,
            object_ids=False,
            object_pose=False,
            force_or_current_readback=False,
            future_GT_joint_or_gripper_commands=False,
            task_specific_rules=False,
            inferred_state="closure obstruction only; not verified same-object grasp",
            config=self.logic.cfg,
            physical_feedback_assumption="ideal scalar joint encoders and arm joint velocities; no sensor noise modeled",
            initial_command_normalized=self.initial_command.tolist(),
            command_scales_m=self.scales.tolist(),
            encoder_calibration=[
                {k: v for k, v in e.items() if k != "entity"} for e in self.primary
            ],
            force="native damped position drive capped at100N per prismaticjoint; no direct external qf injection",
            release="generic weak opening drive; no contact-conditioned local clearance",
            native_drive=[
                dict(
                    name=e["name"],
                    stiffness=e["stiffness"],
                    damping=e["damping"],
                    force_limit=e["native_limit"],
                )
                for e in self.entries
            ],
        )


class GripRule(BaseGripRule):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.arm_indices, self.arm_scope = arm_indices(self.robot)
        assert all(len(x) == 12 for x in self.arm_indices)

    def step(self, desired):
        selected = np.stack(
            [
                np.asarray(getattr(self.robot, s + "_entity").get_qvel())[
                    self.arm_indices[i]
                ].copy()
                for i, s in enumerate(("left", "right"))
            ]
        )
        result = super().step(desired)
        assert np.array_equal(np.max(abs(selected), axis=1), self.trace["arm_speed_rad_s"])
        self.trace["arm_velocity_selected_rad_s"] = selected
        return result

    def spec(self):
        result = super().spec()
        result["arm_velocity_scope"] = self.arm_scope
        result["arm_velocity_source"] = (
            "Explicit configured left/right arm joints only; excludes all finger and body joints."
        )
        result["secondary_finger_velocity_used"] = False
        return result


class GraceRecorder:
    def __init__(self, dt, cfg):
        self.dt = float(dt)
        self.cfg = cfg
        self.active = np.zeros(2, bool)
        self.age = 0.0
        self.tick = 0
        self.events = []

    def step(self, flags):
        flags = np.asarray(flags, bool)
        assert flags.shape == (2,)
        before = self.active.copy()
        self.active = flags.copy()
        if flags.any() and not before.any():
            self.age = 0.0
            self.events.append(
                dict(
                    event="start",
                    tick=self.tick,
                    seconds=self.tick * self.dt,
                    sides=np.flatnonzero(flags).tolist(),
                )
            )
        if before.any() and not flags.any():
            self.events.append(
                dict(
                    event="end",
                    tick=self.tick,
                    seconds=self.tick * self.dt,
                    duration_s=self.age,
                    reason="confirmation_completed_or_evidence_lost_or_limit",
                )
            )
            self.age = 0.0
        if flags.any():
            self.age += self.dt
        self.tick += 1
        return bool(flags.any())
