"""Differentiable forward kinematics and CCM rasterization shared by observation and D."""

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F


def gl_projection(fx, fy, cx, cy, W, H, near=0.01, far=100.0):
    """OpenCV X-right Y-down Z-forward to rasterizer clip space, pixel centers."""
    return np.array(
        [
            [2 * fx / W, 0, 2 * (cx + 0.5) / W - 1, 0],
            [0, -2 * fy / H, 1 - 2 * (cy + 0.5) / H, 0],
            [0, 0, (far + near) / (far - near), -2 * far * near / (far - near)],
            [0, 0, 1, 0],
        ],
        dtype=np.float64,
    )


@dataclass
class MaskCamera:
    K: np.ndarray
    C: np.ndarray
    width: int
    height: int
    link: str | None = None
    mount: np.ndarray | None = None


def resize_camera(camera, width, height):
    """Pixel-center resize, matching area/bilinear align_corners=False."""
    sx, sy = width / camera.width, height / camera.height
    K = np.array(camera.K, dtype=float, copy=True)
    K[0] *= sx
    K[1] *= sy
    K[0, 2] += (sx - 1) / 2
    K[1, 2] += (sy - 1) / 2
    return MaskCamera(K, np.asarray(camera.C), int(width), int(height), camera.link, camera.mount)


def stratified_pixels(mask, maximum):
    """Deterministic round-robin sampling of occupied image grid cells."""
    mask = np.asarray(mask, bool)
    y, x = np.nonzero(mask)
    if maximum < 1:
        raise ValueError("sample budget must be positive")
    if len(x) <= maximum:
        return np.column_stack((x, y))
    h, w = mask.shape
    nx = max(1, math.ceil(math.sqrt(maximum * w / h)))
    ny = max(1, math.ceil(maximum / nx))
    keys = (y * ny // h) * nx + x * nx // w
    order = np.argsort(keys, kind="stable")
    boundaries = np.r_[0, np.flatnonzero(np.diff(keys[order])) + 1, len(order)]
    cells = [order[a:b] for a, b in zip(boundaries[:-1], boundaries[1:])]
    # Median first, then progressively sample the rest of each occupied cell.
    cells = [
        c[np.argsort(np.abs(np.arange(len(c)) - (len(c) - 1) / 2), kind="stable")] for c in cells
    ]
    selected, depth = [], 0
    while len(selected) < maximum:
        for cell in cells:
            if depth < len(cell):
                selected.append(cell[depth])
                if len(selected) == maximum:
                    break
        depth += 1
    selected = np.asarray(selected)
    return np.column_stack((x[selected], y[selected]))


class TorchRobot:
    """Batched URDF/Composite FK compiled from the existing model's constants."""

    def __init__(self, model, canonical, device="cpu", dtype=torch.float32):
        self.device, self.dtype = torch.device(device), dtype
        self.state_names = list(model.state_names)
        self.trees = []
        children = model.models if hasattr(model, "models") else [("", model)]
        self.tool_links = []
        for prefix, child in children:
            if not hasattr(child, "joints"):
                raise TypeError("CCM rendering requires a URDF or CompositeRobotModel")
            names = {j["child"] for j in child.joints}
            roots = sorted({j["parent"] for j in child.joints} - names)
            if len(roots) != 1:
                raise ValueError("expected one URDF root")
            ordered, known = [], {roots[0]}
            pending = list(child.joints)
            while pending:
                ready = [j for j in pending if j["parent"] in known]
                if not ready:
                    raise ValueError("cyclic or disconnected URDF")
                for j in ready:
                    pending.remove(j)
                    known.add(j["child"])
                    axis = self.tensor(j["axis"])
                    if j["type"] in ("revolute", "continuous"):
                        if float(torch.linalg.vector_norm(axis)) == 0:
                            raise ValueError("rotation axis must be nonzero")
                        axis = axis / torch.linalg.vector_norm(axis)
                    x, y, z = axis.unbind()
                    zero = axis.new_zeros(())
                    cross = torch.stack((zero, -z, y, z, zero, -x, -y, x, zero)).reshape(3, 3)
                    ordered.append((j, self.tensor(j["origin"]), axis, cross, cross @ cross))
            self.trees.append(
                (
                    prefix,
                    roots[0],
                    ordered,
                    self.tensor(child.root_transform),
                    dict(child.joint_drivers),
                    dict(child.joint_constants),
                    dict(child.mimics),
                )
            )
            # Tool ROIs come from known kinematics, never from a predicted label.
            for side in ("left", "right"):
                candidates = [
                    (int(self.state_names[index].rsplit("_", 1)[-1]), name)
                    for name, (index, _, _) in child.joint_drivers.items()
                    if self.state_names[index].startswith(side + "_joint_")
                ]
                if candidates:
                    joint = max(candidates)[1]
                    link = next(j["child"] for j in child.joints if j["name"] == joint)
                    self.tool_links.append(f"{prefix}::{link}" if prefix else link)
        self.link_names = list(canonical.link_names)
        ids = np.asarray(canonical.vertex_link_ids, dtype=np.int64)
        reference = np.asarray(canonical.vertices) * canonical.scale + canonical.center
        local = np.empty_like(reference, dtype=float)
        for index, name in enumerate(self.link_names):
            pose = np.asarray(canonical.reference_poses[name])
            rows = ids == index
            local[rows] = (reference[rows] - pose[:3, 3]) @ pose[:3, :3]
        self.local = self.tensor(local)
        self.vertex_owners = torch.as_tensor(ids, device=self.device)
        self.canonical = self.tensor(canonical.vertices)
        self.vertex_groups = []
        order = []
        for i, name in enumerate(self.link_names):
            rows = np.flatnonzero(ids == i)
            if len(rows):
                self.vertex_groups.append((name, self.tensor(local[rows])))
                order.append(rows)
        order = np.concatenate(order)
        if len(order) != len(ids):
            raise ValueError("invalid canonical vertex ownership")
        self.vertex_inverse = torch.as_tensor(
            np.argsort(order), device=self.device, dtype=torch.long
        )
        # No face_link_ids are read. Triangle indices are geometry, not labels.
        self.faces = torch.as_tensor(np.asarray(canonical.faces, np.int32), device=self.device)
        self.scale = float(canonical.scale)
        self._cameras = {}

    def tensor(self, value):
        return torch.as_tensor(np.array(value, copy=True), device=self.device, dtype=self.dtype)

    def body_poses(self, q):
        if q.shape[-1] != len(self.state_names):
            raise ValueError("wrong state dimension")
        eye = torch.eye(4, device=q.device, dtype=q.dtype).expand(*q.shape[:-1], 4, 4)
        result = {}
        for prefix, root, joints, root_pose, drivers, constants, mimics in self.trees:
            values = {name: q.new_full(q.shape[:-1], value) for name, value in constants.items()}
            values.update(
                {
                    name: q[..., index] * scale + offset
                    for name, (index, scale, offset) in drivers.items()
                }
            )
            for _ in range(len(mimics) + 1):
                for name, (source, scale, offset) in mimics.items():
                    if name not in values and source in values:
                        values[name] = values[source] * scale + offset
            poses = {root: eye}
            for j, origin, axis, cross, cross2 in joints:
                pose = poses[j["parent"]] @ origin
                if j["type"] in ("revolute", "continuous", "prismatic"):
                    value = values.get(j["name"], q.new_zeros(q.shape[:-1]))
                    motion = eye.clone()
                    if j["type"] == "prismatic":
                        motion[..., :3, 3] = value[..., None] * axis
                    else:
                        rotation = (
                            torch.eye(3, device=q.device, dtype=q.dtype)
                            + torch.sin(value)[..., None, None] * cross
                            + (1 - torch.cos(value))[..., None, None] * cross2
                        )
                        motion[..., :3, :3] = rotation
                    pose = pose @ motion
                poses[j["child"]] = pose
            result.update(
                {
                    (f"{prefix}::{name}" if prefix else name): root_pose @ pose
                    for name, pose in poses.items()
                }
            )
        return result

    def world_vertices(self, q, vertex_indices=None, *, poses=None):
        poses = self.body_poses(q) if poses is None else poses
        if vertex_indices is None:
            # Reduce per link with GEMM instead of expanding one 4x4 matrix
            # per vertex. Backward then avoids millions of contended atomic
            # additions to the same pose, especially expensive in float64.
            chunks = [
                local @ poses[name][..., :3, :3].transpose(-1, -2) + poses[name][..., None, :3, 3]
                for name, local in self.vertex_groups
            ]
            return torch.cat(chunks, dim=-2).index_select(-2, self.vertex_inverse)
        transforms = torch.stack([poses[name] for name in self.link_names], dim=-3)
        owners = self.vertex_owners[vertex_indices]
        local = self.local[vertex_indices]
        owned = transforms[..., owners, :, :]
        return (owned[..., :3, :3] @ local[..., None]).squeeze(-1) + owned[..., :3, 3]

    def camera_constants(self, camera):
        key = (
            tuple(np.asarray(camera.K).ravel()),
            tuple(np.asarray(camera.C).ravel()),
            camera.link,
            None if camera.mount is None else tuple(np.asarray(camera.mount).ravel()),
        )
        if key not in self._cameras:
            self._cameras[key] = (
                self.tensor(camera.K),
                self.tensor(camera.C),
                None if camera.mount is None else self.tensor(camera.mount),
            )
        return self._cameras[key]

    def camera_pose(self, q, camera, *, poses=None):
        _, C, mount = self.camera_constants(camera)
        if camera.link is None:
            return C.expand(*q.shape[:-1], 4, 4)
        if mount is None:
            raise ValueError("moving camera requires mount")
        poses = self.body_poses(q) if poses is None else poses
        return poses[camera.link] @ mount

    def project_points(self, q, camera, points, *, poses=None):
        C = self.camera_pose(q, camera, poses=poses)
        K, _, _ = self.camera_constants(camera)
        xyz = (points - C[..., None, :3, 3]) @ C[..., :3, :3]
        h = xyz @ K.T
        return h[..., :2] / h[..., 2:].clamp_min(0.01), xyz[..., 2]


class FloatRobotRenderer:
    """nvdiffrast float/AA renderer; a missing GPU is an explicit error."""

    def __init__(self, robot, supersample=2):
        if robot.device.type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("CCM rendering requires CUDA and nvdiffrast")
        # The environment enables TF32. Its rounded GEMMs differ between
        # single-state and batched FK/projection, moving wrist silhouettes by
        # pixels and changing the objective between initialization and joint
        # fitting. Enforce IEEE float32 in this solver process.
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        import nvdiffrast.torch as dr

        self.dr, self.robot, self.device, self.dtype = dr, robot, robot.device, robot.dtype
        self.scale, self.supersample = robot.scale, int(supersample)
        self.attributes = robot.canonical.float()[None].contiguous()
        with torch.cuda.device(self.device):
            self.ctx = dr.RasterizeCudaContext()
        self._topology_hash = dr.antialias_construct_topology_hash(self.robot.faces)
        self._projections = {}

    def prepare_geometry(self, q):
        # Evaluation-local only: never retain a graph across optimizer calls.
        q = q[None] if q.ndim == 1 else q
        poses = self.robot.body_poses(q)
        vertices = self.robot.world_vertices(q, poses=poses)
        homogeneous = torch.cat((vertices, torch.ones_like(vertices[..., :1])), -1)
        return poses, homogeneous

    def _antialias(self, colors, raster, clip, faces):
        # One native forward/backward; topology alone is invariant across poses.
        return self.dr.antialias(colors, raster, clip, faces, topology_hash=self._topology_hash)


class SceneRenderer(FloatRobotRenderer):
    """Same visual robot + frozen known initial scene in one z buffer."""

    def __init__(self, robot, vertices, faces):
        super().__init__(robot, 2)
        self.scene = robot.tensor(vertices)
        self.faces = torch.cat(
            [
                robot.faces,
                torch.as_tensor(faces, device=robot.device, dtype=torch.int32) + len(robot.local),
            ]
        ).contiguous()
        robot_attrs = torch.cat(
            [torch.ones_like(robot.canonical[:, :1]), robot.canonical + 0.5], -1
        )
        self.scene_attributes = (
            torch.cat([robot_attrs, torch.zeros((len(vertices), 4), device=robot.device)], 0)[None]
            .float()
            .contiguous()
        )
        self._topology_hash = self.dr.antialias_construct_topology_hash(self.faces)

    def render(self, q, camera, *, geometry=None):

        q = q[None] if q.ndim == 1 else q
        poses, homogeneous = self.prepare_geometry(q) if geometry is None else geometry
        scene = torch.cat([self.scene, torch.ones_like(self.scene[:, :1])], -1)
        homogeneous = torch.cat([homogeneous, scene[None].expand(len(q), -1, -1)], 1)
        C = self.robot.camera_pose(q, camera, poses=poses)
        large = resize_camera(
            camera, camera.width * self.supersample, camera.height * self.supersample
        )
        key = (large.width, large.height, tuple(np.asarray(large.K).ravel()))
        if key not in self._projections:
            K = large.K
            self._projections[key] = self.robot.tensor(
                gl_projection(K[0, 0], K[1, 1], K[0, 2], K[1, 2], large.width, large.height)
            )
        clip = (
            (homogeneous @ (self._projections[key] @ torch.linalg.inv(C)).transpose(-1, -2))
            .float()
            .contiguous()
        )
        rast, _ = self.dr.rasterize(
            self.ctx, clip, self.faces, resolution=[large.height, large.width]
        )
        values, _ = self.dr.interpolate(
            getattr(self, "view_attributes", {}).get(camera.link, self.scene_attributes),
            rast,
            self.faces,
        )
        aa = torch.cat(
            [
                self._antialias(
                    values[i : i + 1].contiguous(),
                    rast[i : i + 1].contiguous(),
                    clip[i : i + 1].contiguous(),
                    self.faces,
                )
                for i in range(len(q))
            ]
        )
        aa = torch.flip(aa, [1]).permute(0, 3, 1, 2)
        aa = F.avg_pool2d(aa, self.supersample).permute(0, 2, 3, 1)
        return aa[..., 0], aa[..., 1:]


LOCAL = {
    "left_camera": ["fl_link4", "fl_link5", "fl_link6", "fl_link7", "fl_link8", "left_camera"],
    "right_camera": ["fr_link4", "fr_link5", "fr_link6", "fr_link7", "fr_link8", "right_camera"],
}


def configure_renderer(renderer, canonical, attrs):
    a = np.asarray(attrs)[:, :4].copy()
    n = len(renderer.scene)
    full = np.concatenate([a, np.zeros((n, 4), np.float32)])
    renderer.scene_attributes = renderer.robot.tensor(full)[None].contiguous()
    renderer.view_attributes = {}
    ids = np.asarray(canonical.vertex_link_ids)
    for view, links in LOCAL.items():
        mask = np.isin(ids, [canonical.link_names.index(x) for x in links])
        v = full.copy()
        v[: len(a)][~mask] = 0
        renderer.view_attributes[view] = renderer.robot.tensor(v)[None].contiguous()
    assert len(renderer.faces) > 0
