import json
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image

from ..protocol import CAMERAS as CAMS
from ..protocol import ROUTES, write
from .diagnostics import ContactAudit, success_components
from .grasp import ArmKinematics, GuardedGrasp
from .gripper import GraceRecorder, GripRule
from .motion import boundary_targets
from .observation import Capture
from .runtime import setup_runtime


def read(p):
    return json.loads(Path(p).read_text())


def run(case, out, cycles, predictor, solver=None):
    variant, policy = ROUTES[case["task"]]
    a = SimpleNamespace(
        out=out,
        mode="pure",
        cycles=cycles,
        variant=variant,
        policy=policy,
        capture_only=predictor is None,
    )
    torch.set_num_threads(2)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    task = None
    video = None
    started = time.monotonic()
    cycles = []
    report = dict(
        completed=False,
        success=False,
        task=case["task"],
        seed=case["seed"],
        max_cycles=a.cycles,
        future_gt_used=False,
        future_gt_ccm_used=False,
        future_gt_joints_used=False,
        future_gt_gripper_controls_used=False,
        GT_reset=False,
        solver="canonical_correspondence120_adaptive_lr030_dual_seed_original_visibility_loss",
        initialization="arm encoders plus primary-derived finger geometry q0; adaptive original dual-seed optimization",
        scene_geometry="current simulator scene for observed CCM only; robot-only future rendering with one-sided visible target coverage; no future scene",
        timing="bounded interpolation; all involved hands complete encoder-based seek/closure dwell, bounded 1.50s overall; obstruction/release dwell may extend nominal 2.133s/chunk; reference phase advances by planned nodes and actual simulation time is reported",
    )
    try:
        r, task = setup_runtime(case, a.out)
        task.scene = r.ClockedScene(task.scene)
        dt = float(task.scene.get_timestep())
        capture = Capture()
        names = list(capture.model.state_names)
        joints = r.resolve_joints(task.robot, names)
        pi, ai = r.arm_mapping(names)
        dof = len(ai) // 2
        grips = [dof, 2 * dof + 1]
        bounds = np.zeros((2 * dof + 2, 2))
        bounds[ai] = np.asarray([joints[i].get_limits()[0] for i in pi])
        bounds[grips] = [0, 1]
        vmax = np.full(len(bounds), 3.0)
        vmax[grips] = 0.2 / 0.055
        amax = np.full(len(bounds), 30.0)
        amax[grips] = 2.0 / 0.055
        current = np.zeros(len(bounds))
        current[ai] = r.actual_state(task.robot)[pi]
        current[grips] = [task.robot.get_left_gripper_val(), task.robot.get_right_gripper_val()]
        velocity = np.zeros_like(current)
        acceleration = np.zeros_like(current)
        lastmeasured = None
        total_ticks = 0
        contact_audit = ContactAudit(task.robot, task.scene)
        contact_samples = []
        dwell_count = 0
        dwell_start = None
        dwell_age = 0
        dwell_sides = []
        dwell_kind = None
        prior_mode = np.zeros(2, int)
        dwell_events = []
        grip_rule = GripRule(
            task.robot,
            current[grips],
            dt,
            policy=a.policy,
            config=dict(post_release_rearm_drop=0.12, probe_confirm_grace=True),
        )
        write(a.out / "gripper_rule.json", grip_rule.spec())
        spatial = GuardedGrasp(
            a.variant, [ArmKinematics(task.robot, i) for i in (0, 1)], [ai[:6], ai[6:]], grips, dt
        )
        report.update(
            spatial_variant=a.variant,
            feedback_closed_loop=True,
            task_aware_policy=False,
            grasp_wait_s=0.7,
        )
        wait_enabled = bool(grip_rule.logic.cfg.get("probe_confirm_grace", False))
        tracking_gate = GraceRecorder(dt, grip_rule.logic.cfg)
        assert wait_enabled == bool(grip_rule.logic.cfg.get("probe_confirm_grace", False))
        report["confirm_grace_enabled"] = wait_enabled
        report["confirm_grace_max_seconds"] = grip_rule.logic.cfg["obstruction_settle_s"]
        report["gripper_policy"] = grip_rule.spec()
        report["control_revision"] = (
            "C17_release_guard"
            if grip_rule.logic.cfg.get("post_release_rearm_drop", 0) > 0
            else "C17_original"
        )
        report["release_policy"] = "encoder-based release; no simulator contact queries in control"
        report["controller_inputs_audit"] = dict(
            simulator_contacts=False,
            object_ids=False,
            object_pose=False,
            force_sensor=False,
            allowed="CCM-derived requested opening, current scalar joint readback, arm velocity and command history",
            diagnostic_contacts="observer only; never passed to controller",
        )
        from .video import RGBRecorder

        video = RGBRecorder(a.out / "rollout_rgb.mp4", fps=15)
        video.add(task)
        record_every = max(1, round(1 / 15 / dt))
        budget = a.cycles
        assert budget > 0
        report.update(
            max_cycles=budget,
            protocol="WAN current RGB/CCM prediction; frozen C17; actual feedback; no GT reset",
            target_sampling="8future nodes at4/15s; fixed13chunk cap independent of expert duration",
            current_simulator_contacts=False,
            current_ccm_from_simulator_geometry=True,
            checkpoint_selection_uses_validation=False,
        )
        for cycle in range(budget):
            folder = a.out / f"cycle_{cycle:04d}"
            folder.mkdir()
            q0 = capture.run(r, task, folder, cycle)
            if lastmeasured is not None:
                from .observation import calibration, project_state

                observable_previous = project_state(
                    lastmeasured, names, calibration(task.robot, names)
                )
                error = float(abs(q0 - observable_previous).max())
                assert error < 1e-8
                write(
                    folder / "feedback_audit.json",
                    dict(
                        passed=True,
                        q0_vs_previous_observable_max=error,
                        secondary_fingers="kinematic estimates from primary encoder",
                    ),
                )
            if a.capture_only:
                report.update(completed=True, termination="capture_smoke", success=None)
                break
            predictor.predict(folder, case, cycle)
            q, actions, names2 = solver.solve(folder, case["task"])
            assert names2 == names and np.array_equal(q[0], q0)
            clipped = np.clip(actions[:, ai], bounds[ai, 0], bounds[ai, 1])
            assert np.max(abs(clipped - actions[:, ai])) < 1e-5
            actions[:, ai] = clipped
            activebounds = bounds.copy()
            activebounds[:, 0] = np.minimum(activebounds[:, 0], np.minimum(actions[0], current))
            activebounds[:, 1] = np.maximum(activebounds[:, 1], np.maximum(actions[0], current))
            dense, timing = boundary_targets(
                actions,
                np.arange(9) * 4 / 15,
                dt,
                vmax,
                amax,
                activebounds,
                current,
                velocity,
                acceleration,
                measured_state=actions[0],
            )
            assert timing["dense_audit"]["passed"]
            write(folder / "timing.json", timing)
            targets = spatial.prepare(dense[1:], cycle)
            vv = np.gradient(targets, dt, axis=0)
            actuals = []
            sent = []
            grip_commands = []
            grip_modes = []
            grip_forces = []
            grip_traces = []
            success = False
            idx = 0
            sent_vel = []
            source_indices = []
            dwell_flags = []
            tracking_flags = []
            previous_sent = current.copy()
            chunk_start_command = current.copy()
            wait_ticks = 0
            while idx < len(targets):
                revised = spatial.review(idx, grip_rule.logic.mode)
                if revised is not None:
                    prior_vel = vv
                    targets = revised
                    vv = np.gradient(targets, dt, axis=0)
                    assert np.array_equal(prior_vel[:idx], vv[:idx])
                command = targets[idx]
                vel = vv[idx].copy()
                grip_cmd, grip_mode = grip_rule.step(command[grips])
                paused = False
                if wait_enabled:
                    logic = grip_rule.logic
                    paused = tracking_gate.step(logic.confirm_grace)
                grip_rule.trace["confirm_grace_active"] = (
                    tracking_gate.active.copy() if paused else np.zeros(2, bool)
                )
                if not paused:
                    entering = (grip_rule.logic.mode == 1) & (prior_mode == 0)
                    entering_hold = (grip_rule.logic.mode == 2) & (prior_mode != 2)
                    if (
                        dwell_start is None
                        and dwell_count < 4
                        and (entering.any() or entering_hold.any() or grip_rule.releasing.any())
                    ):
                        dwell_start = idx
                        dwell_age = 0
                        dwell_count += 1
                        dwell_kind = (
                            "release"
                            if grip_rule.releasing.any()
                            else "closure"
                            if entering_hold.any()
                            else "seek"
                        )
                        dwell_sides = np.flatnonzero(
                            grip_rule.releasing
                            if dwell_kind == "release"
                            else entering_hold
                            if dwell_kind == "closure"
                            else entering
                        ).tolist()
                        dwell_events.append(
                            dict(
                                event="start",
                                cycle=cycle,
                                target_index=idx,
                                physics_tick=total_ticks,
                                sides=dwell_sides,
                                kind=dwell_kind,
                            )
                        )
                    if dwell_start is not None and dwell_kind != "release":
                        dwell_sides = sorted(
                            set(dwell_sides)
                            | set(np.flatnonzero(grip_rule.logic.mode > 0).tolist())
                        )
                    dwelling = dwell_start is not None
                    if dwelling:
                        vel[:] = 0
                        dwell_age += 1
                else:
                    dwelling = False
                    command = command.copy()
                    command[ai] = previous_sent[ai]
                    vel[ai] = 0.0
                    wait_ticks += 1
                    assert wait_ticks * dt <= 30.0, "Finite per-chunk tracking wait exceeded"
                physical = q0.copy()
                physical[pi] = command[ai]
                pv = np.zeros(len(names))
                pv[pi] = vel[ai]
                grip_traces.append({k: v.copy() for k, v in grip_rule.trace.items()})
                r.command_state(task.robot, joints, names, physical, pv, gripper_commands=grip_cmd)
                applied_force = grip_rule.apply()
                task.scene.step()
                total_ticks += 1
                grip_commands.append(grip_cmd)
                grip_modes.append(grip_mode)
                grip_forces.append(applied_force)
                actuals.append(r.actual_state(task.robot).copy())
                sent.append(command.copy())
                sent_vel.append(vel)
                source_indices.append(idx)
                dwell_flags.append(dwelling)
                tracking_flags.append(paused)
                previous_sent = command.copy()
                success = bool(task.check_success())
                if total_ticks % record_every == 0:
                    video.add(task)
                if total_ticks % max(1, round(1 / 15 / dt)) == 0:
                    contact_samples.append(
                        dict(
                            tick=total_ticks,
                            seconds=total_ticks * dt,
                            contacts=contact_audit.sample(),
                            components=success_components(task, case["task"]),
                        )
                    )
                if not paused:
                    prior_mode = grip_rule.logic.mode.copy()
                    if dwelling:
                        if dwell_kind == "release":
                            ready = (
                                all(not grip_rule.releasing[s] for s in dwell_sides)
                                and dwell_age * dt >= 0.04
                            )
                        else:
                            # A second hand can begin seeking while the first hand is settling.
                            # Wait for every involved hand using only controller state and encoders.
                            ready = (
                                all(
                                    grip_rule.logic.mode[s] == 0
                                    or (
                                        grip_rule.logic.mode[s] == 2
                                        and (
                                            grip_rule.logic.age[s] >= 0.65
                                            or (
                                                grip_rule.logic.age[s] >= 0.20
                                                and abs(grip_rule.filtered_velocity[s]) < 0.004
                                            )
                                        )
                                    )
                                    for s in dwell_sides
                                )
                                and dwell_age * dt >= 0.04
                            )
                        if ready or dwell_age * dt >= 1.50:
                            dwell_events.append(
                                dict(
                                    event="end",
                                    cycle=cycle,
                                    target_index=idx,
                                    physics_tick=total_ticks,
                                    duration_s=dwell_age * dt,
                                    reason="ready_" + dwell_kind if ready else "timeout",
                                )
                            )
                            dwell_start = None
                            idx += 1
                    else:
                        idx += 1
                if success:
                    break
            write(folder / "spatial_plan.json", spatial.report())
            indices = np.asarray(source_indices)
            waiting = np.asarray(tracking_flags)
            dwelling_array = np.asarray(dwell_flags)
            expected = targets[indices].copy()
            prior_commands = np.concatenate(
                [chunk_start_command[None], np.asarray(sent)[:-1]], axis=0
            )
            expected[np.ix_(waiting, ai)] = prior_commands[np.ix_(waiting, ai)]
            expected_vel = vv[indices].copy()
            expected_vel[dwelling_array] = 0
            expected_vel[np.ix_(waiting, ai)] = 0
            assert np.array_equal(np.asarray(sent), expected) and np.array_equal(
                np.asarray(sent_vel), expected_vel
            )
            assert np.isin(np.diff(source_indices), [0, 1]).all() and source_indices[0] == 0
            assert not waiting[-1] or success
            write(
                folder / "dwell_audit.json",
                dict(
                    passed=True,
                    spatial_waypoint_order_exact=True,
                    zero_velocity_only_during_recorded_dwell=True,
                    confirm_grace_holds_previous_arm=True,
                    added_confirm_grace_seconds=float(waiting.sum() * dt),
                    dwell_events=dwell_events,
                ),
            )
            write(folder / "confirm_grace_events.json", tracking_gate.events)
            lastmeasured = actuals[-1]
            current = sent[-1].copy()
            # Each complete planned chunk has zero analytical endpoint derivatives.
            velocity = np.zeros_like(current)
            acceleration = np.zeros_like(current)
            np.savez_compressed(
                folder / "execution.npz",
                measured_qpos=np.asarray(actuals),
                targets=np.asarray(sent),
                target_velocities=np.asarray(sent_vel),
                planned_target_index=np.asarray(source_indices),
                dwell_flags=np.asarray(dwell_flags),
                inserted_confirm_grace=np.asarray(tracking_flags),
                physics_dt=dt,
                state_names=names,
                gripper_commands=np.asarray(grip_commands),
                gripper_force_mode=np.asarray(grip_modes),
                finger_applied_force=np.asarray(grip_forces),
                **{key: np.asarray([x[key] for x in grip_traces]) for key in grip_traces[0]},
            )
            before_step = np.concatenate([q0[None], np.asarray(actuals)[:-1]], axis=0)
            primary = grip_rule.primary
            expected_encoder = np.stack(
                [
                    (
                        before_step[
                            :,
                            names.index(
                                ("left" if e["side"] == 0 else "right") + "_gripper_" + e["name"]
                            ),
                        ]
                        - e["bias"]
                    )
                    / e["mult"]
                    for e in primary
                ],
                axis=1,
            )
            logged_encoder = np.asarray([x["measured_opening_m"] for x in grip_traces])
            encoder_error = float(np.max(np.abs(expected_encoder - logged_encoder)))
            assert encoder_error < 1e-8, ("encoder is not actual joint state", encoder_error)
            write(
                folder / "encoder_input_audit.json",
                dict(
                    passed=True,
                    max_error_m=encoder_error,
                    source="physical primary actuated joint qpos before each physics step",
                    command_cache_used_as_measurement=False,
                ),
            )
            write(folder / "gripper_events.json", grip_rule.events)
            obs = r.capture_diagnostic_rgb(task)
            for n in CAMS:
                Image.fromarray(obs[n]["rgb"]).save(folder / f"after_{n}.jpg")
            err = abs(np.asarray(actuals)[:, pi] - np.asarray(sent)[:, ai]) * 180 / np.pi
            row = dict(
                cycle=cycle,
                success=success,
                actual_sim_seconds=total_ticks * dt,
                chunk_sim_seconds=len(sent) * dt,
                solve_seconds=read(folder / "solve.json")["seconds"],
                wan_seconds=read(folder / "prediction.meta.json")["seconds"],
                tracking_mae_deg=float(err.mean()),
                measurements=r.measurements(task, case["task"]),
            )
            row["success_components"] = success_components(task, case["task"])
            cycles.append(row)
            write(folder / "result.json", row)
            write(a.out / "progress.json", dict(cycles=cycles, updated=time.time()))
            if success:
                report.update(success=True, termination="native_success")
                break
        if not a.capture_only and not report["success"]:
            # End-of-trajectory actuator settling. No additional waypoints or GT inputs.
            hold_target = current.copy()
            settle = a.out / "terminal_settle"
            settle.mkdir()
            state = []
            commands = []
            gripper = []
            forces = []
            motor = []
            traces = []
            native_success = []
            start_components = success_components(task, case["task"])
            for settle_tick in range(round(0.5 / dt)):
                grip_cmd, grip_mode = grip_rule.step(hold_target[grips])
                physical = q0.copy()
                physical[pi] = hold_target[ai]
                r.command_state(
                    task.robot,
                    joints,
                    names,
                    physical,
                    np.zeros(len(names)),
                    gripper_commands=grip_cmd,
                )
                force = grip_rule.apply()
                motor.append([float(e["joint"].get_drive_target()[0]) for e in grip_rule.entries])
                traces.append({k: v.copy() for k, v in grip_rule.trace.items()})
                task.scene.step()
                total_ticks += 1
                state.append(r.actual_state(task.robot).copy())
                commands.append(hold_target.copy())
                gripper.append(grip_cmd.copy())
                forces.append(force.copy())
                passed = bool(task.check_success())
                native_success.append(passed)
                if total_ticks % record_every == 0:
                    video.add(task)
                if total_ticks % max(1, round(1 / 15 / dt)) == 0:
                    contact_samples.append(
                        dict(
                            tick=total_ticks,
                            seconds=total_ticks * dt,
                            terminal_settle=True,
                            contacts=contact_audit.sample(),
                            components=success_components(task, case["task"]),
                        )
                    )
                if passed:
                    report.update(success=True, termination="native_success_during_terminal_settle")
                    break
            np.savez_compressed(
                settle / "execution.npz",
                measured_qpos=np.asarray(state),
                targets=np.asarray(commands),
                target_velocities=np.zeros_like(commands),
                gripper_commands=np.asarray(gripper),
                finger_motor_targets=np.asarray(motor),
                finger_applied_force=np.asarray(forces),
                physics_dt=dt,
                state_names=names,
                native_success=np.asarray(native_success),
                **{k: np.asarray([t[k] for t in traces]) for k in traces[0]},
            )
            assert np.array_equal(
                np.asarray(commands),
                np.broadcast_to(hold_target, (len(commands), len(hold_target))),
            )
            audit = dict(
                passed=True,
                maximum_seconds=0.5,
                actual_seconds=len(commands) * dt,
                last_waypoint_unchanged=True,
                arm_velocity_zero=True,
                future_GT_controls=False,
                started_after_fixed_prediction_budget=True,
                start_components=start_components,
                end_components=success_components(task, case["task"]),
                success=report["success"],
            )
            write(settle / "audit.json", audit)
            report["terminal_settle"] = audit
            obs = r.capture_diagnostic_rgb(task)
            for n in CAMS:
                Image.fromarray(obs[n]["rgb"]).save(settle / f"after_{n}.jpg")
        if not a.capture_only:
            report.update(
                completed=True,
                simulation_seconds=total_ticks * dt,
                termination=report.get("termination", "cycle_budget_exhausted"),
                measurements=r.measurements(task, case["task"]),
            )
            report["final_success_components"] = success_components(task, case["task"])
    except BaseException:
        report["error"] = traceback.format_exc()
        raise
    finally:
        if "contact_samples" in locals():
            write(a.out / "contact_samples.json", contact_samples)
        if "grip_rule" in locals():
            write(a.out / "gripper_events.json", grip_rule.events)
        if "tracking_gate" in locals():
            write(a.out / "confirm_grace_events.json", tracking_gate.events)
        if "dwell_events" in locals():
            write(a.out / "dwell_events.json", dwell_events)
        if video:
            report["rollout_video_frames"] = video.frames
            video.close()
        if task:
            task.close_env(clear_cache=True)
        report.update(cycles=cycles, wall_seconds=time.monotonic() - started)
        write(a.out / "report.json", report)
    return report
