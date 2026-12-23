"""RoboTwin scene setup, actuator access and diagnostics."""

from __future__ import annotations

import importlib
import os
import random
import sys
import time
import types
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import yaml

from ..protocol import TILT
from ..protocol import write as atomic_json


def _actual_arm(robot, side: str, arm_dof: int) -> np.ndarray:
    getter = getattr(robot, f"get_{side}_arm_real_jointState")
    return np.asarray(getter()[:arm_dof], np.float64)


def _actual_gripper_joints(robot, side: str) -> tuple[list[str], np.ndarray]:
    """Read the physical positions of all gripper joints."""

    entity = getattr(robot, f"{side}_entity")
    configured = getattr(robot, f"{side}_gripper")
    joints = [item[0] for item in configured if item[0] is not None]
    active = list(entity.get_active_joints())
    qpos = np.asarray(entity.get_qpos(), np.float64)
    return (
        [joint.get_name() for joint in joints],
        np.asarray([qpos[active.index(joint)] for joint in joints], np.float64),
    )


def _robot_actor_ids(robot) -> np.ndarray:
    """Return SAPIEN per-scene entity IDs for all links of both robot arms."""

    ids = set()
    articulations = [robot.left_entity]
    if robot.right_entity is not robot.left_entity:
        articulations.append(robot.right_entity)
    for articulation in articulations:
        for link in articulation.get_links():
            entity = link.get_entity()
            ids.add(int(entity.get_per_scene_id()))
    if not ids:
        raise RuntimeError("RoboTwin robot exposes no SAPIEN actor IDs")
    return np.asarray(sorted(ids), np.int64)


def _camera(task, camera_name: str):
    """Return the live SAPIEN camera backing one saved observation stream."""

    if camera_name == "left_camera":
        camera = getattr(task.cameras, "left_camera", None)
        if camera is not None:
            return camera
    elif camera_name == "right_camera":
        camera = getattr(task.cameras, "right_camera", None)
        if camera is not None:
            return camera
    else:
        for camera, name in zip(
            task.cameras.static_camera_list,
            task.cameras.static_camera_name,
        ):
            if name == camera_name:
                return camera
    raise RuntimeError(f"RoboTwin scene has no {camera_name}")


def _actual_gripper(robot, side: str) -> float:
    """Read and normalize the physical base gripper joint for one side."""

    entity = getattr(robot, f"{side}_entity")
    joints = getattr(robot, f"{side}_gripper")
    low, high = getattr(robot, f"{side}_gripper_scale")
    if not joints or joints[0][0] is None:
        return 0.0
    active = list(entity.get_active_joints())
    qpos = np.asarray(entity.get_qpos(), np.float64)
    value = qpos[active.index(joints[0][0])]
    return float(np.clip((value - low) / (high - low), 0.0, 1.0))


class SavedPlanner:
    def __init__(self, *args, **kwargs):
        pass

    def plan_grippers(self, now_val, target_val):
        return dict(
            num_step=200,
            per_step=(target_val - now_val) / 200,
            result=np.linspace(now_val, target_val, 200),
        )

    def __getattr__(self, name):
        raise RuntimeError(f"Unexpected online planning call: {name}")


class ClockedScene:
    def __init__(self, scene):
        self.scene, self.ticks = scene, 0

    def step(self):
        self.scene.step()
        self.ticks += 1

    def __getattr__(self, name):
        return getattr(self.scene, name)


def scene_snapshot(task):
    actors = []
    for actor in task.scene.get_all_actors():
        pose = actor.get_pose()
        actors.append(dict(name=actor.get_name(), pose=np.r_[pose.p, pose.q].tolist()))
    return sorted(actors, key=lambda x: (x["name"], x["pose"]))


def resolve_joints(robot, names):
    mapping = {}
    for side in ("left", "right"):
        for i, joint in enumerate(getattr(robot, f"{side}_arm_joints")):
            mapping[f"{side}_joint_{i + 1}"] = joint
        for joint, *_ in getattr(robot, f"{side}_gripper"):
            if joint is not None:
                mapping[f"{side}_gripper_{joint.get_name()}"] = joint
    if set(names) != set(mapping):
        raise ValueError(f"Physical joint mapping mismatch: {set(names) ^ set(mapping)}")
    return [mapping[name] for name in names]


def actual_state(robot):
    parts = []
    for side in ("left", "right"):
        dof = len(getattr(robot, f"{side}_arm_joints"))
        parts += [
            _actual_arm(robot, side, dof),
            _actual_gripper_joints(robot, side)[1],
        ]
    return np.concatenate(parts)


def command_state(robot, joints, names, target, velocity, gripper_commands=None):
    entities = [robot.left_entity]
    if robot.right_entity is not robot.left_entity:
        entities.append(robot.right_entity)
    for entity in entities:
        robot._entity_qf(entity)  # official gravity/passive-force compensation
    for name, joint, position, speed in zip(names, joints, target, velocity):
        if gripper_commands is not None and "gripper" in name:
            continue
        joint.set_drive_target(float(position))
        joint.set_drive_velocity_target(float(speed))
    if gripper_commands is not None:
        for side, command in zip(("left", "right"), gripper_commands):
            # The controller already limits gripper speed.
            robot.set_gripper(float(command), side, gripper_eps=0.0)
        return
    # RoboTwin checks grasp success against the commanded openings.
    for side in ("left", "right"):
        base = getattr(robot, f"{side}_gripper")[0][0].get_name()
        low, high = getattr(robot, f"{side}_gripper_scale")
        opening = (target[names.index(f"{side}_gripper_{base}")] - low) / (high - low)
        setattr(robot, f"{side}_gripper_val", float(np.clip(opening, 0, 1)))


def task_measurements(task):
    if hasattr(task, "bottle") and hasattr(task, "qpose_tag"):
        point = np.asarray(task.bottle.get_functional_point(0), float)
        side = "left" if task.qpose_tag == 0 else "right"
        return dict(
            bottle_functional_point=point.tolist(),
            active_arm=side,
            height_m=float(point[2]),
            height_threshold_m=0.9,
            lateral_threshold_passed=bool(point[0] < -0.15 if side == "left" else point[0] > 0.15),
            left_actual_base_opening=_actual_gripper(task.robot, "left"),
            right_actual_base_opening=_actual_gripper(task.robot, "right"),
        )
    cup = np.asarray(task.cup.get_functional_point(0, "pose").p, float)
    coaster = np.asarray(task.coaster.get_functional_point(0, "pose").p, float)
    return dict(
        cup_functional_point=cup.tolist(),
        coaster_functional_point=coaster.tolist(),
        xy_distance_m=float(np.linalg.norm((cup - coaster)[:2])),
        z_distance_m=float(abs(cup[2] - coaster[2])),
        left_open_command=bool(task.is_left_gripper_open()),
        right_open_command=bool(task.is_right_gripper_open()),
        left_actual_base_opening=_actual_gripper(task.robot, "left"),
        right_actual_base_opening=_actual_gripper(task.robot, "right"),
    )


def initialize_task(task, case, cfg, out, unstable_error):
    cfg["eval_instruction"] = "seen"
    random.seed(case["seed"])
    task.setup_demo(now_ep_num=case["episode"], seed=case["seed"], is_test=cfg["eval_mode"], **cfg)
    from .cameras import overhead

    overhead(task, case)
    return task


def setup_runtime(case, out, *, plan=False):
    args = SimpleNamespace(
        robotwin_root=Path(os.environ["ROBOTWIN_ROOT"]),
        task=case["task"],
        task_config=case["task_config"],
        embodiment="aloha-agilex",
        base_distance=None,
    )
    return sys.modules[__name__], setup_task(args, case, out, plan=plan)


def arm_mapping(names):
    dof = sum(n.startswith("left_joint_") for n in names)
    physical = [
        names.index(f"{side}_joint_{i}") for side in ("left", "right") for i in range(1, dof + 1)
    ]
    action = list(range(dof)) + list(range(dof + 1, 2 * dof + 1))
    return physical, action


def install_stability_settling(task, seed, out, max_checks=1):
    """Record the stability check performed during scene setup."""
    if max_checks != 1:
        raise ValueError("Only one stability check is allowed")
    original = task.check_stable
    records = []

    def check_stable():
        for index in range(max_checks):
            started = time.monotonic()
            passed, unstable = original()
            records.append(
                dict(
                    seed=seed,
                    check=len(records) + 1,
                    check_in_scene=index + 1,
                    max_checks=max_checks,
                    scene_id=id(task.scene),
                    passed=bool(passed),
                    unstable_objects=list(unstable),
                    seconds=time.monotonic() - started,
                )
            )
            atomic_json(out / "stability_checks.json", records)
            if passed:
                return passed, unstable
        return passed, unstable

    task.check_stable = check_stable


def capture_diagnostic_rgb(task):
    """Render logging frames without get_obs() or random-light resampling."""
    task.cameras.update_wrist_camera(
        task.robot.left_camera.get_pose(), task.robot.right_camera.get_pose()
    )
    task.scene.update_render()
    task.cameras.update_picture()
    return task.cameras.get_rgb()


def setup_task(a, accepted, out, *, plan=False):
    render_device = os.environ.get("ROBOTWIN_RENDER_DEVICE")
    if render_device:
        import sapien

        if render_device.startswith("cuda:"):
            import torch

            # Keep a CUDA runtime context alive across scene resets for OIDN.
            torch.cuda.init()

        def create_scene(engine, config):
            sapien.physx.set_scene_config(config)
            return sapien.Scene(
                [sapien.physx.PhysxCpuSystem(), sapien.render.RenderSystem(render_device)]
            )

        sapien.Engine.create_scene = create_scene
    root = a.robotwin_root
    asset = root / "assets/embodiments" / a.embodiment
    cfg = yaml.safe_load((root / "env_cfg/task_config" / f"{a.task_config}.yml").read_text())
    cfg["camera"] = TILT["camera"].copy()
    embodiment = yaml.safe_load((asset / "config.yml").read_text())
    cfg.update(
        task_name=a.task,
        task_config=a.task_config,
        save_path=str(out / "cache"),
        need_plan=plan,
        save_data=False,
        render_freq=0,
        left_joint_path=[],
        right_joint_path=[],
        left_robot_file=str(asset),
        right_robot_file=str(asset),
        left_embodiment_config=deepcopy(embodiment),
        right_embodiment_config=deepcopy(embodiment),
        dual_arm_embodied=(a.base_distance is None),
        embodiment_name=a.embodiment,
        eval_mode=a.task_config != "demo_clean",
        eval_video_log=False,
    )
    if a.base_distance is not None:
        cfg["embodiment_dis"] = a.base_distance
    cfg["data_type"].update(rgb=True, depth=True, qpos=True)
    os.chdir(root)
    if str(root) not in sys.path:
        sys.path.append(str(root))
    if not plan:
        planner = types.ModuleType("envs.robot.planner")
        planner.CuroboPlanner = planner.MplibPlanner = SavedPlanner
        sys.modules[planner.__name__] = planner
        from envs.robot.robot import Robot

        def no_planner(self, scene=None):
            self.communication_flag = False
            self.left_planner = SavedPlanner()
            self.right_planner = SavedPlanner()

        Robot.set_planner = no_planner
    task = getattr(importlib.import_module("envs." + a.task), a.task)()
    from envs.utils.create_actor import UnStableError

    install_stability_settling(task, accepted["seed"], out)
    return initialize_task(task, accepted, cfg, out, UnStableError)


def measurements(task, task_name):
    if task_name == "adjust_bottle":
        return task_measurements(task)
    pot_info = {}
    if task_name == "lift_pot":
        p = task.pot.get_pose()
        left = np.asarray(task.robot.get_left_tcp_pose()[:3])
        right = np.asarray(task.robot.get_right_tcp_pose()[:3])
        pot_info = dict(
            pot_model_id=int(task.model_id),
            pot_pose=np.r_[p.p, p.q].tolist(),
            left_contact_error_m=float(
                np.linalg.norm(left - np.asarray(task.pot.get_contact_point(0)[:3]))
            ),
            right_contact_error_m=float(
                np.linalg.norm(right - np.asarray(task.pot.get_contact_point(1)[:3]))
            ),
        )
    return dict(
        task=task_name,
        **pot_info,
        actors=scene_snapshot(task),
        left_tcp=np.asarray(task.robot.get_left_tcp_pose()).tolist(),
        right_tcp=np.asarray(task.robot.get_right_tcp_pose()).tolist(),
    )
