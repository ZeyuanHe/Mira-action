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
from .motion import boundary_targets
from .observation import Capture
from .runtime import setup_runtime
from .video import VideoSet


def read(p):
    return json.loads(Path(p).read_text())


MODES = ["pure"]
ARMS = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]
GRIPS = [6, 13]
from .observation import calibration, project_state


def run(case, out, cycles, predictor, solver=None):
    ident = case["task"] + "_" + str(case["seed"])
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
    start = time.monotonic()
    cycles = []
    total_ticks = 0
    lastmeasured = None
    report = dict(
        completed=False,
        success=False,
        task=case["task"],
        seed=case["seed"],
        mode=a.mode,
        max_cycles=a.cycles,
        future_gt_used=False,
        contacts_used=False,
        current_simulator_ccm=True,
        decoder="pure SigLIP2-Large DiT1024 IDM",
        execution="native expert-command targets; common interpolation; no post-IDM grasp rule",
    )
    try:
        r, task = setup_runtime(case, a.out)
        task.scene = r.ClockedScene(task.scene)
        dt = float(task.scene.get_timestep())
        capture = Capture()
        names = list(capture.model.state_names)
        joints = r.resolve_joints(task.robot, names)
        pi, ai = r.arm_mapping(names)
        assert ai == ARMS
        scales = np.array([getattr(task.robot, s + "_gripper_scale") for s in ["left", "right"]])
        cal = calibration(task.robot, names)

        def actual_action(q):
            result = np.zeros(14)
            result[ai] = q[pi]
            for side, c in enumerate(cal):
                opening = (q[c["primary_index"]] - c["primary_bias"]) / c["primary_mult"]
                result[GRIPS[side]] = (opening - scales[side, 0]) / (
                    scales[side, 1] - scales[side, 0]
                )
            return result

        bounds = np.zeros((14, 2))
        bounds[ai] = np.asarray([joints[i].get_limits()[0] for i in pi])
        bounds[GRIPS] = [0, 1]
        vmax = np.full(14, 3.0)
        vmax[GRIPS] = 0.2 / 0.055
        amax = np.full(14, 30.0)
        amax[GRIPS] = 2 / 0.055
        current = actual_action(r.actual_state(task.robot))
        current[GRIPS] = [task.robot.get_left_gripper_val(), task.robot.get_right_gripper_val()]
        velocity = np.zeros(14)
        acceleration = np.zeros(14)
        video = VideoSet(a.out, CAMS, 320, 240, 15)
        drives = []
        for side in ["left", "right"]:
            for joint, m, b in getattr(task.robot, side + "_gripper"):
                if joint is not None:
                    drives.append(
                        dict(
                            side=side,
                            name=joint.get_name(),
                            stiffness=joint.get_stiffness(),
                            damping=joint.get_damping(),
                            force_limit=joint.get_force_limit(),
                        )
                    )
        write(a.out / "native_drive.json", dict(drives=drives, overridden=False))
        for cycle in range(a.cycles):
            folder = a.out / f"cycle_{cycle:04d}"
            folder.mkdir()
            q0 = capture.run(r, task, folder, cycle)
            if lastmeasured is not None:
                err = float(abs(q0 - project_state(lastmeasured, names, cal)).max())
                assert err < 1e-8
                write(
                    folder / "feedback_audit.json", dict(passed=True, max_error=err, no_reset=True)
                )
            physical_start = actual_action(q0)
            write(
                folder / "interface.json",
                dict(
                    physical_start=physical_start.tolist(),
                    previous_command=current.tolist(),
                    previous_gripper_command=current[GRIPS].tolist(),
                    calibration=cal,
                    scales=scales.tolist(),
                    command_cache_used_as_measurement=False,
                    case=ident,
                    cycle=cycle,
                ),
            )
            for view in CAMS:
                video.write(view, np.asarray(Image.open(folder / f"actual_{view}.jpg")))
            if a.capture_only:
                report.update(completed=True, success=None, termination="capture_only")
                break
            wstart = time.monotonic()
            predictor.predict(folder, case, cycle)
            wm = read(folder / "prediction.meta.json")
            audit = read(folder / "idm_audit.json")
            idm_wait = audit["seconds"]
            wan_wait = time.monotonic() - wstart
            solve_wait = 0.0
            raw = np.load(folder / "idm.npy")
            actions = np.clip(raw, bounds[:, 0], bounds[:, 1])
            actions[0, ai] = physical_start[ai]
            # Arms are geometric coordinates; IDM fingers are DRIVE COMMANDS, not measured aperture.
            # Preserve the predicted first gripper command. The connector starts from the last sent
            # command, so a holding target of 0 is never replaced by an object-blocked aperture of 0.7.
            assert np.array_equal(actions[0, ai], physical_start[ai])
            assert np.array_equal(actions[:, GRIPS], np.clip(raw[:, GRIPS], 0, 1))
            write(
                folder / "action_interface_audit.json",
                dict(
                    passed=True,
                    first_node=actions[0].tolist(),
                    physical_state=physical_start.tolist(),
                    previous_command=current.tolist(),
                    arm_first_error=0.0,
                    gripper_command_error=0.0,
                    gripper_measurement_substituted=False,
                    gripper_nodes_preserved=True,
                    future_clipped_values=int(np.sum(raw[1:] != actions[1:])),
                    native_command_output=True,
                ),
            )
            np.save(folder / "executed_waypoints.npy", actions)
            active = bounds.copy()
            active[:, 0] = np.minimum(active[:, 0], np.minimum(physical_start, current))
            active[:, 1] = np.maximum(active[:, 1], np.maximum(physical_start, current))
            dense, timing = boundary_targets(
                actions,
                np.arange(9) * 4 / 15,
                dt,
                vmax,
                amax,
                active,
                current,
                velocity,
                acceleration,
            )
            timing["anchor_source"] = (
                "mixed semantics: measured arm q0 plus predicted IDM gripper command0; previous full command anchors connector"
            )
            assert timing["dense_audit"]["passed"]
            write(folder / "timing.json", timing)
            targets = dense[1:]
            vv = np.gradient(targets, dt, axis=0)
            actuals = []
            sent = []
            success = False
            for command, vel in zip(targets, vv):
                physical = q0.copy()
                physical[pi] = command[ai]
                pv = np.zeros(len(names))
                pv[pi] = vel[ai]
                r.command_state(
                    task.robot, joints, names, physical, pv, gripper_commands=command[GRIPS]
                )
                task.scene.step()
                total_ticks += 1
                actuals.append(r.actual_state(task.robot).copy())
                sent.append(command.copy())
                success = bool(task.check_success())
                if total_ticks % max(1, round(1 / 15 / dt)) == 0:
                    obs = r.capture_diagnostic_rgb(task)
                    for view in CAMS:
                        video.write(view, obs[view]["rgb"])
                if success:
                    break
            lastmeasured = actuals[-1]
            current = sent[-1].copy()
            velocity = np.zeros(14)
            acceleration = np.zeros(14)
            np.savez_compressed(
                folder / "execution.npz",
                measured_qpos=np.asarray(actuals),
                targets=np.asarray(sent),
                gripper_commands=np.asarray(sent)[:, GRIPS],
                target_velocities=vv[: len(sent)],
                physics_dt=dt,
                state_names=names,
            )
            obs = r.capture_diagnostic_rgb(task)
            for view in CAMS:
                Image.fromarray(obs[view]["rgb"]).save(folder / f"after_{view}.jpg")
            row = dict(
                cycle=cycle,
                success=success,
                actual_sim_seconds=total_ticks * dt,
                chunk_sim_seconds=len(sent) * dt,
                solve_seconds=0.0,
                idm_seconds=read(folder / "idm_audit.json")["seconds"],
                wan_seconds=wm["seconds"],
                wan_wait_seconds=wan_wait,
                solver_wait_seconds=solve_wait,
                idm_wait_seconds=idm_wait,
                measurements=r.measurements(task, case["task"]),
            )
            cycles.append(row)
            write(folder / "result.json", row)
            write(a.out / "progress.json", dict(cycles=cycles, time=time.time()))
            if success:
                report.update(success=True, termination="native_success")
                break
        if not a.capture_only:
            if not report["success"]:
                for _ in range(round(0.5 / dt)):
                    physical = q0.copy()
                    physical[pi] = current[ai]
                    r.command_state(
                        task.robot,
                        joints,
                        names,
                        physical,
                        np.zeros(len(names)),
                        gripper_commands=current[GRIPS],
                    )
                    task.scene.step()
                    total_ticks += 1
                    if bool(task.check_success()):
                        report.update(success=True, termination="native_success_terminal_settle")
                        break
            report.update(
                completed=True,
                simulation_seconds=total_ticks * dt,
                termination=report.get("termination", "budget_exhausted"),
                measurements=r.measurements(task, case["task"]),
            )
    except BaseException:
        report["error"] = traceback.format_exc()
        raise
    finally:
        if video:
            video.close()
        if task:
            task.close_env(clear_cache=True)
        report.update(cycles=cycles, wall_seconds=time.monotonic() - start)
        write(a.out / "report.json", report)
    return report
