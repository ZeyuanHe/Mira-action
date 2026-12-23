"""ALOHA joint transforms and per-arm coordinates on the fixed reference mesh."""

from __future__ import annotations

import json
import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import trimesh
import yaml
from scipy.spatial.transform import Rotation

from ..protocol import RESOURCES


@dataclass
class Canonical:
    vertices: np.ndarray
    reference_vertices: np.ndarray
    faces: np.ndarray
    vertex_link_ids: np.ndarray
    face_link_ids: np.ndarray
    link_names: list[str]
    reference_poses: dict[str, np.ndarray]
    center: np.ndarray
    scale: float


def load_canonical_glb(glb, meta):
    """Load a frozen reference mesh, including its per-link reference transforms."""
    mesh = trimesh.load(glb, force="mesh", process=False)
    vertices, faces = np.asarray(mesh.vertices), np.asarray(mesh.faces)
    ids = np.asarray(meta["vertex_link_ids"], np.int64)
    names = meta["link_names"]
    center = np.asarray(meta["normalization"]["base_center"], np.float64)
    scale = float(meta["normalization"]["base_scale"])
    face_ids = ids[faces]
    poses = {n: np.asarray(meta["reference_link_poses"][n], np.float64) for n in names}
    return Canonical(
        vertices, vertices * scale + center, faces, ids, face_ids[:, 0], names, poses, center, scale
    )


def rpy_xyz(el):
    o = el.find("origin")
    xyz = np.zeros(3)
    rpy = np.zeros(3)
    if o is not None:
        if o.get("xyz"):
            xyz = np.array([float(x) for x in o.get("xyz").split()])
        if o.get("rpy"):
            rpy = np.array([float(x) for x in o.get("rpy").split()])
    r, p, y = rpy
    Rx = np.array([[1, 0, 0], [0, np.cos(r), -np.sin(r)], [0, np.sin(r), np.cos(r)]])
    Ry = np.array([[np.cos(p), 0, np.sin(p)], [0, 1, 0], [-np.sin(p), 0, np.cos(p)]])
    Rz = np.array([[np.cos(y), -np.sin(y), 0], [np.sin(y), np.cos(y), 0], [0, 0, 1]])
    T = np.eye(4)
    T[:3, :3] = Rz @ Ry @ Rx
    T[:3, 3] = xyz
    return T


def axis_rot(axis, theta):
    a = axis / np.linalg.norm(axis)
    c, s = np.cos(theta), np.sin(theta)
    C = 1 - c
    x, y, z = a
    R = np.array(
        [
            [x * x * C + c, x * y * C - z * s, x * z * C + y * s],
            [y * x * C + z * s, y * y * C + c, y * z * C - x * s],
            [z * x * C - y * s, z * y * C + x * s, z * z * C + c],
        ]
    )
    T = np.eye(4)
    T[:3, :3] = R
    return T


def link_poses(joints, qmap):
    """Forward kinematics over the URDF tree -> world pose per link."""
    children = {}
    for j in joints:
        children.setdefault(j["parent"], []).append(j)
    parents = {j["child"] for j in joints}
    roots = [j["parent"] for j in joints if j["parent"] not in parents]
    root = roots[0] if roots else joints[0]["parent"]
    poses = {root: np.eye(4)}
    stack = [root]
    while stack:
        p = stack.pop()
        for j in children.get(p, []):
            T = poses[p] @ j["origin"]
            if j["type"] in ("revolute", "continuous"):
                T = T @ axis_rot(j["axis"], qmap.get(j["name"], 0.0))
            elif j["type"] == "prismatic":
                t = np.eye(4)
                t[:3, 3] = j["axis"] * qmap.get(j["name"], 0.0)
                T = T @ t
            poses[j["child"]] = T
            stack.append(j["child"])
    return poses


class URDFRobotModel:
    """URDF tree with an explicit dataset-state to URDF-joint mapping."""

    def __init__(
        self,
        urdf_path: str | Path,
        state_names: list[str],
        state_limits: np.ndarray,
        joint_drivers: dict[str, tuple[int, float, float]],
        joint_constants: dict[str, float] | None = None,
        root_transform: np.ndarray | None = None,
    ):
        self.asset_path = Path(urdf_path).resolve()
        self.state_names = list(state_names)
        self.state_limits = np.asarray(state_limits, np.float64)
        self.joint_drivers = dict(joint_drivers)
        self.joint_constants = dict(joint_constants or {})

        self.root_transform = np.asarray(
            np.eye(4) if root_transform is None else root_transform, np.float64
        )
        if self.state_limits.shape != (len(self.state_names), 2):
            raise ValueError("state_limits must be [D,2]")
        root = ET.parse(self.asset_path).getroot()
        self.joints, self.mimics = [], {}
        for joint in root.findall("joint"):
            limit = joint.find("limit")
            self.joints.append(
                {
                    "name": joint.get("name"),
                    "type": joint.get("type"),
                    "parent": joint.find("parent").get("link"),
                    "child": joint.find("child").get("link"),
                    "origin": rpy_xyz(joint),
                    "axis": np.asarray(
                        [
                            float(x)
                            for x in (
                                joint.find("axis").get("xyz").split()
                                if joint.find("axis") is not None
                                else "0 0 1".split()
                            )
                        ]
                    ),
                    "lower": float(limit.get("lower"))
                    if limit is not None and limit.get("lower")
                    else None,
                    "upper": float(limit.get("upper"))
                    if limit is not None and limit.get("upper")
                    else None,
                }
            )
            mimic = joint.find("mimic")
            if mimic is not None:
                self.mimics[joint.get("name")] = (
                    mimic.get("joint"),
                    float(mimic.get("multiplier", 1.0)),
                    float(mimic.get("offset", 0.0)),
                )

    def qmap(self, state):
        state = np.asarray(state, np.float64)
        values = dict(self.joint_constants)
        values.update(
            {
                joint: float(scale * state[index] + offset)
                for joint, (index, scale, offset) in self.joint_drivers.items()
            }
        )
        for _ in range(len(self.mimics) + 1):
            changed = False
            for name, (source, scale, offset) in self.mimics.items():
                if source in values and name not in values:
                    values[name] = scale * values[source] + offset
                    changed = True
            if not changed:
                break
        return values

    def body_poses(self, state, names=None):
        poses = link_poses(self.joints, self.qmap(state))
        poses = {name: self.root_transform @ pose for name, pose in poses.items()}
        if names is None:
            return poses
        return {str(name): poses[str(name)] for name in names}


def _pose(values) -> np.ndarray:
    """RoboTwin/SAPIEN pose list is xyz + wxyz."""
    values = np.asarray(values, np.float64)
    result = np.eye(4)
    result[:3, 3] = values[:3]
    result[:3, :3] = Rotation.from_quat([values[4], values[5], values[6], values[3]]).as_matrix()
    return result


def _urdf_joint_limits(path: Path) -> dict[str, tuple[float, float]]:
    result = {}
    for joint in ET.parse(path).getroot().findall("joint"):
        limit = joint.find("limit")
        if limit is None or limit.get("lower") is None or limit.get("upper") is None:
            if joint.get("type") == "continuous":
                result[joint.get("name")] = (-np.pi, np.pi)
            continue
        low, high = float(limit.get("lower")), float(limit.get("upper"))
        result[joint.get("name")] = (min(low, high), max(low, high))
    return result


def _drivers(
    config: dict,
    side: int,
    state_names: list[str],
) -> dict[str, tuple[int, float, float]]:
    side_name = ("left", "right")[side]
    drivers = {
        name: (state_names.index(f"{side_name}_joint_{index + 1}"), 1.0, 0.0)
        for index, name in enumerate(config["arm_joints_name"][side])
    }
    base = config["gripper_name"][side]
    gripper_joints = [base["base"], *[item[0] for item in base.get("mimic", [])]]
    direct_names = [f"{side_name}_gripper_{name}" for name in gripper_joints]
    direct_present = [name in state_names for name in direct_names]
    if not all(direct_present):
        missing = [name for name, present in zip(direct_names, direct_present) if not present]
        raise ValueError(
            "RoboTwin CCM requires actual qpos for every physical gripper "
            f"joint; missing {missing}. Replay the trajectory first."
        )
    drivers.update(
        {
            joint: (state_names.index(state_name), 1.0, 0.0)
            for joint, state_name in zip(gripper_joints, direct_names)
        }
    )
    return drivers


def build_model(episode: SimpleNamespace, robotwin_root: str | Path):
    root = Path(robotwin_root).resolve()
    embodiment = str(episode.metadata["embodiment"])
    asset_dir = root / "assets" / "embodiments" / embodiment
    config = yaml.safe_load((asset_dir / "config.yml").read_text())
    urdf = (asset_dir / config["urdf_path"]).resolve()
    state_names = list(episode.state_names)
    arm_dof = len(config["arm_joints_name"][0])
    if any(len(names) != arm_dof for names in config["arm_joints_name"]):
        raise ValueError(f"{embodiment}: left/right arm dimensions disagree")
    limits_by_name = _urdf_joint_limits(urdf)
    limits_by_state = {}
    for side, side_name in enumerate(("left", "right")):
        for index, name in enumerate(config["arm_joints_name"][side]):
            limits_by_state[f"{side_name}_joint_{index + 1}"] = limits_by_name.get(
                name, (-np.pi, np.pi)
            )
        gripper = config["gripper_name"][side]
        for name in [gripper["base"], *[item[0] for item in gripper.get("mimic", [])]]:
            limits_by_state[f"{side_name}_gripper_{name}"] = limits_by_name.get(
                name, (-np.pi, np.pi)
            )
    unknown = [name for name in state_names if name not in limits_by_state]
    if unknown:
        raise ValueError(f"{embodiment}: unknown RoboTwin state names {unknown}")
    state_limits = np.asarray([limits_by_state[name] for name in state_names], np.float64)
    state_limits[:, 0] = np.minimum(state_limits[:, 0], episode.state.min(0) - 1e-6)
    state_limits[:, 1] = np.maximum(state_limits[:, 1], episode.state.max(0) + 1e-6)

    poses = config.get("robot_pose", [[0, 0, 0, 1, 0, 0, 0]])
    if embodiment == "aloha-agilex":
        drivers = {
            **_drivers(config, 0, state_names),
            **_drivers(config, 1, state_names),
        }
        return URDFRobotModel(
            urdf,
            episode.state_names,
            state_limits,
            drivers,
            root_transform=_pose(poses[0]),
        )

    raise ValueError(embodiment)


REST_ID = "cec0e92b88b36b7cad8f86a9c65a364e06c8412136b6f350675ec66498a08a7d"


@lru_cache(maxsize=1)
def model_and_canonical():
    meta = json.loads((RESOURCES / "aloha.json").read_text())
    ep = SimpleNamespace(
        state=np.array(meta["reference_state"])[None],
        state_names=meta["state_names"],
        metadata=dict(embodiment="aloha-agilex"),
    )
    model = build_model(ep, Path(os.environ["ROBOTWIN_ROOT"]))
    return model, load_canonical_glb(RESOURCES / "aloha.glb", meta)


def encoding(canonical):
    import numpy as np

    ids = np.asarray(canonical.vertex_link_ids)
    names = canonical.link_names
    world = np.asarray(canonical.vertices) * canonical.scale + canonical.center
    attrs = np.zeros((len(ids), 7), np.float32)
    sides = []
    for side, (prefix, cam) in enumerate([("fl_", "left_camera"), ("fr_", "right_camera")]):
        links = [f"{prefix}link{j}" for j in range(1, 9)] + [cam]
        mask = np.isin(ids, [names.index(n) for n in links])
        lo = world[mask].min(0)
        hi = world[mask].max(0)
        offset = np.array([0.12 if side == 0 else 0.58, 0.0, 0.0])
        gain = np.array([0.42, 1.0, 1.0])
        u = (world[mask] - lo) / (hi - lo)
        attrs[mask, 0] = 1
        attrs[mask, 1:4] = offset + gain * u
        attrs[mask, 4 + side] = 1
        assert np.max(abs((attrs[mask, 1:4] - offset) / gain * (hi - lo) + lo - world[mask])) < 1e-6
        sides.append(
            dict(
                side=["left", "right"][side],
                links=links,
                bounds_m=[lo.tolist(), hi.tolist()],
                offset=offset.tolist(),
                gain=gain.tolist(),
                mm_per_lsb=((hi - lo) / gain / 255 * 1000).tolist(),
            )
        )
    attrs[:, 6] = 1
    spec = dict(
        version="arm-per-axis-r-split-v2",
        canonical_rest_id=REST_ID,
        arms=sides,
        background=[0, 0, 0],
        RGB_ranges=dict(R_left=[0.12, 0.54], R_right=[0.58, 1.0], GB=[0.0, 1.0]),
        fixed_across_episodes=True,
        body_occluder=True,
        foreground="max(RGB)>24/255 for solver; explicit alpha for stored validity",
        hdf5_ccm="encoded_RGB - 0.5; not physical XYZ; use this encoding manifest to invert",
    )
    return attrs, world, spec
