"""Solver objective: canonical surface correspondences, visual alignment and a motion prior."""

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
import trimesh
from scipy.ndimage import binary_erosion
from scipy.spatial import cKDTree

from ..robotwin.render import (
    SceneRenderer,
    TorchRobot,
    configure_renderer,
    resize_camera,
    stratified_pixels,
)
from .actions import aloha_indices


@dataclass
class SequenceOptions:
    lr: float = 0.06
    mask_weight: float = 0.5
    seed_weight: float = 0.0001
    motion_weight: float = 0.001
    min_steps: int = 100
    stable_window: int = 30
    relative_loss_tolerance: float = 1e-4
    normalized_step_tolerance: float = 5e-4


class IndependentFingerCoordinates:
    def __init__(self, names, limits, q0, device="cpu"):
        self.names = list(names)
        self.q0 = np.array(q0)
        arm, _, fingers = aloha_indices(names)
        fingerids = [i for pair in fingers for i in pair]
        self.ids = list(range(len(names)))
        self.fingers = fingers
        self.expansion = torch.arange(len(names), device=device)
        self.limits = torch.as_tensor(np.asarray(limits).copy(), device=device, dtype=torch.float32)

        def values(armval, fingerval):
            a = np.full(len(names), armval)
            a[fingerids] = fingerval
            return torch.tensor(a, device=device, dtype=torch.float32)

        self.speed = values(3.0, 0.2)
        self.scale = values(0.2, 0.01)
        self.prior = values(0.3, 0.01)
        self.initial = torch.tensor(np.asarray(q0), device=device, dtype=torch.float32)

    def expand(self, u):
        return u.index_select(-1, self.expansion)

    def project(self, u, previous, dt):
        out = []
        prev = previous
        for row in u:
            low = torch.maximum(self.limits[:, 0], prev - self.speed * dt)
            high = torch.minimum(self.limits[:, 1], prev + self.speed * dt)
            row = row.clamp(low, high)
            out.append(row)
            prev = row
        return torch.stack(out)


class CCMObjective:
    def __init__(self, model, canonical, q0, cameras, images, scene, attrs, folder):
        self.options = SequenceOptions()
        self.folder = folder
        self.q0 = np.array(q0)
        self.names = list(model.state_names)
        self.robot = TorchRobot(model, canonical, device="cuda", dtype=torch.float32)
        self.renderer = SceneRenderer(self.robot, *scene)
        self.coords = IndependentFingerCoordinates(
            model.state_names, model.state_limits, q0, "cuda"
        )
        self.views = {}
        for name, pixels in images.items():
            target = torch.tensor(np.asarray(pixels), device="cuda", dtype=torch.float32)
            if pixels.dtype == np.uint8:
                target = target / 255.0
            h, w = target.shape[1:3]
            mask = (target.max(-1).values > 24 / 255).float()
            # Exclude antialiased boundaries from canonical coordinate matching.
            interior = 1 - F.max_pool2d(1 - mask[:, None], 3, stride=1, padding=1)[:, 0]
            self.views[name] = dict(
                camera=resize_camera(cameras[name], w, h),
                target=target,
                mask=mask,
                interior=interior,
            )
        self.T = len(target)
        self.attr = np.asarray(attrs)
        self.canonical = canonical
        self.samples = {}
        self.point_only = False
        self.point_weight = 0.15
        # Camera policy is known at deployment; no target segmentation or scene information.

        configure_renderer(self.renderer, self.canonical, self.attr)
        f = np.asarray(self.canonical.faces)
        owners = np.asarray(self.canonical.vertex_link_ids)
        keep = (self.attr[f, 0] > 0.99).all(1) & (owners[f] == owners[f[:, 0, None]]).all(1)
        self.tri = f[keep]
        self.tri_colors = self.attr[self.tri, 1:4]
        self.tree = cKDTree(self.tri_colors.mean(1))
        self.local = self.robot.local.cpu().numpy()
        self.owner = owners[self.tri[:, 0]]
        for name, v in self.views.items():
            for t, target in enumerate(v["target"].cpu().numpy()):
                samples = self.associate(target)
                allowed = (
                    None
                    if name == "head_camera"
                    else (
                        {f"fl_link{k}" for k in [4, 5, 6, 7, 8]} | {"left_camera"}
                        if name == "left_camera"
                        else {f"fr_link{k}" for k in [4, 5, 6, 7, 8]} | {"right_camera"}
                    )
                )
                self.samples[name, t] = (
                    samples if allowed is None else [x for x in samples if x[0] in allowed]
                )
        _, _, pairs = aloha_indices(self.names)
        self.finger_ids = [i for pair in pairs for i in pair]
        self.finger_links = {i: set() for i in self.finger_ids}
        for prefix, root, joints, root_pose, drivers, constants, mimics in self.robot.trees:
            for j, *_ in joints:
                if j["name"] not in drivers:
                    continue
                idx = drivers[j["name"]][0]
                if idx not in self.finger_links:
                    continue
                children = {j["child"]}
                for _ in joints:
                    children |= {jj["child"] for jj, *_ in joints if jj["parent"] in children}
                self.finger_links[idx] |= {
                    f"{prefix}::{link}" if prefix else link for link in children
                }
        self.finger_support = {}
        for t in range(self.T):
            counts = [
                sum(
                    w
                    for name in self.views
                    for link, local, uv, w in self.samples[name, t]
                    if link in self.finger_links[i]
                )
                for i in self.finger_ids
            ]
            self.finger_support[t] = self.robot.tensor(counts)

    def associate(self, target):
        chunks = []
        for lo, hi in [(0.115, 0.545), (0.575, 1.001)]:
            mask = (target[..., 0] >= lo) & (target[..., 0] <= hi) & (target.max(-1) > 0.1)
            mask = binary_erosion(mask, iterations=3)
            uv = stratified_pixels(mask, 256)
            rgb = target[uv[:, 1], uv[:, 0]] + (0.5 / 255)
            if len(rgb) == 0:
                continue
            _, near = self.tree.query(rgb, k=24)
            tri = self.tri_colors[near].reshape(-1, 3, 3)
            query = np.repeat(rgb, 24, axis=0)
            closest = trimesh.triangles.closest_point(tri, query)
            dist = np.linalg.norm(closest - query, axis=1).reshape(-1, 24)
            pick = dist.argmin(1)
            row = np.arange(len(rgb))
            idx = near[row, pick]
            err = dist[row, pick]
            cp = closest.reshape(-1, 24, 3)[row, pick]
            bary = trimesh.triangles.points_to_barycentric(self.tri_colors[idx], cp)
            local = (self.local[self.tri[idx]] * bary[..., None]).sum(1)
            valid = np.isfinite(local).all(1) & (err < 0.018)
            chunks.append((uv[valid], local[valid], self.owner[idx[valid]], err[valid]))
        if not chunks:
            return []
        uv = np.concatenate([x[0] for x in chunks])
        local = np.concatenate([x[1] for x in chunks])
        owner = np.concatenate([x[2] for x in chunks])
        out = []
        # Balance small articulated links against large forearm faces; cap per-link weight.
        for i in np.unique(owner):
            m = owner == i
            if m.sum() < 3:
                continue
            out.append(
                (
                    self.robot.link_names[i],
                    self.robot.tensor(local[m]),
                    self.robot.tensor(uv[m]),
                    min(int(m.sum()), 40),
                )
            )
        return out

    def point_loss(self, u, indices):
        q = self.coords.expand(u)
        poses = self.robot.body_poses(q)
        loss = q.sum() * 0
        weight = 0
        for b, t in enumerate(indices):
            p = {k: v[b] for k, v in poses.items()}
            for name, v in self.views.items():
                for link, local, uv, w in self.samples[name, int(t)]:
                    pose = p[link]
                    world = local @ pose[:3, :3].T + pose[:3, 3]
                    projected, depth = self.robot.project_points(q[b], v["camera"], world, poses=p)
                    residual = (projected - uv) / 10
                    robust = (torch.sqrt((residual**2).sum(-1) + 0.1**2) - 0.1).mean()
                    robust = robust + 10 * torch.relu(0.01 - depth).mean()
                    # Head and moving wrist projection are differentiated through the same FK.
                    weight_view = 1 if name == "head_camera" else 0.5
                    loss = loss + weight_view * w * robust
                    weight += weight_view * w
        return loss / max(weight, 1)

    def visibility_data_loss(self, u, indices):
        q = self.coords.expand(u)
        geometry = self.renderer.prepare_geometry(q)
        total = 0.0
        parts = {}
        weights = 0.0
        for name, v in self.views.items():
            alpha, rgb = self.renderer.render(q, v["camera"], geometry=geometry)
            target = v["target"][indices]
            mask = v["mask"][indices]
            interior = v["interior"][indices]
            err = torch.sqrt(((rgb - target) ** 2).sum(-1) + 0.02**2) - 0.02
            ccm = (err * interior).sum((-1, -2)) / interior.sum((-1, -2)).clamp_min(1) / 0.1
            mass = mask.sum((-1, -2)).clamp_min(32)
            missing = 0.0
            for k in [1, 4, 16]:
                a = torch.nn.functional.avg_pool2d(alpha[:, None], k, k)
                m = torch.nn.functional.avg_pool2d(mask[:, None], k, k)
                missing += torch.relu(m - a).square().sum((1, 2, 3)) * k * k / mass / 3
            weight = 1.0 if name == "head_camera" else 0.5
            total += weight * (ccm + self.options.mask_weight * missing).mean()
            weights += weight
            parts[name] = dict(ccm=ccm.mean(), missing=missing.mean())
        return total / weights, parts

    def data_loss(self, u, indices):
        point = self.point_loss(u, indices)
        if self.point_only:
            return point, {"canonical_reprojection": {"pixels10": point}}
        data, parts = self.visibility_data_loss(u, indices)
        parts["canonical_reprojection"] = {"pixels10": point}
        return data + self.point_weight * point, parts

    def objective(self, u, indices, seed, previous):
        data, parts = self.data_loss(u, indices)
        prior = ((u - seed) / self.coords.prior).square().mean()
        motion = ((u[:1] - previous) / self.coords.prior).square().mean()
        temporal = u.sum() * 0
        value = data + self.options.seed_weight * prior
        value += self.options.motion_weight * motion
        return value, dict(
            data=data,
            prior=prior,
            acceleration=temporal,
            **{n + "_" + k: x for n, d in parts.items() for k, x in d.items()},
        )
