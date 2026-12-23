"""Synchronized RGB, current CCM and primary-encoder joint observations."""

import cv2
import numpy as np
import torch
from PIL import Image

from ..protocol import CAMERAS as CAMS
from ..protocol import write
from .cameras import configure_capture, mount_camera
from .geometry import encoding, model_and_canonical
from .render import MaskCamera, SceneRenderer, TorchRobot
from .runtime import _camera, _robot_actor_ids


def calibration(robot, names):
    rows = []
    for si, side in enumerate(["left", "right"]):
        configured = [
            (j, float(m), float(b))
            for j, m, b in getattr(robot, side + "_gripper")
            if j is not None
        ]
        primary, m, b = configured[0]
        primary_name = side + "_gripper_" + primary.get_name()
        entries = [
            dict(
                name=side + "_gripper_" + j.get_name(),
                index=names.index(side + "_gripper_" + j.get_name()),
                mult=mm,
                bias=bb,
            )
            for j, mm, bb in configured
        ]
        rows.append(
            dict(
                side=side,
                primary_name=primary_name,
                primary_index=names.index(primary_name),
                primary_mult=m,
                primary_bias=b,
                entries=entries,
            )
        )
    assert len(rows) == 2 and sum(len(r["entries"]) for r in rows) == sum(
        "gripper" in n for n in names
    )
    return rows


def project_state(actual, names, rows):
    """Derive the finger positions from each gripper's primary encoder."""
    actual = np.asarray(actual)
    out = actual.copy()
    for r in rows:
        opening = (actual[..., r["primary_index"]] - r["primary_bias"]) / r["primary_mult"]
        for e in r["entries"]:
            out[..., e["index"]] = opening * e["mult"] + e["bias"]
    return out


def scene_mesh(task):
    robotids = _robot_actor_ids(task.robot)
    vertices = []
    faces = []
    offset = 0
    actors = list(task.scene.get_all_actors())
    for art in task.scene.get_all_articulations():
        actors += list(art.get_links())
    for actor in actors:
        if hasattr(actor, "get_entity"):
            actor = actor.get_entity()
        if actor.get_per_scene_id() in robotids:
            continue
        for comp in actor.components:
            if "RenderBody" not in type(comp).__name__:
                continue
            for shape in comp.render_shapes:
                T = (actor.get_pose() * shape.local_pose).to_transformation_matrix()
                for part in shape.parts:
                    raw = np.asarray(part.vertices)
                    scale = np.asarray(shape.scale) if hasattr(shape, "scale") else np.ones(3)
                    if hasattr(shape, "half_size"):
                        scale = np.asarray(shape.half_size) / np.maximum(
                            np.max(np.abs(raw), axis=0), 1e-9
                        )
                    if type(shape).__name__ == "RenderShapeSphere":
                        scale = np.full(
                            3,
                            float(shape.radius)
                            / max(float(np.linalg.norm(raw, axis=1).max()), 1e-9),
                        )
                    v = raw * scale
                    vertices.append(v @ T[:3, :3].T + T[:3, 3])
                    faces.append(np.asarray(part.triangles).reshape(-1, 3) + offset)
                    offset += len(v)
    return np.concatenate(vertices), np.concatenate(faces).astype(np.int32)


class Capture:
    def __init__(self):
        self.model, self.canonical = model_and_canonical()
        self.attrs, _, self.spec = encoding(self.canonical)
        self.robot = TorchRobot(self.model, self.canonical, "cuda", torch.float32)
        self.renderer = None
        self.faces = None

    def run(self, r, task, folder, cycle):
        actual_q = r.actual_state(task.robot).copy()
        state_calibration = calibration(task.robot, self.model.state_names)
        q = project_state(actual_q, self.model.state_names, state_calibration)
        write(
            folder / "state_input_audit.json",
            dict(
                primary_only=True,
                secondary_source="known mimic kinematics, not an independent encoder",
                calibration=state_calibration,
            ),
        )
        np.savez_compressed(
            folder / "observation_truth.npz",
            actual_qpos=actual_q,
            state_names=self.model.state_names,
        )
        frames, cameras, verts, faces = self.views(r, task, actual_q, folder)
        write(folder / "current_renderer_variant.json", self.current_renderer_audit)
        rgb, ccm = [], []
        for name in CAMS:
            jpeg, values, valid = frames[name]
            # Training decodes these JPEGs without swapping channels.
            rgb.append(cv2.imdecode(jpeg, cv2.IMREAD_COLOR))
            # Match the float32 round trip through the HDF5 offset before quantization.
            pixels = np.clip(((values - 0.5) + 0.5) * 255, 0, 255).astype(np.uint8)
            pixels[~valid] = 0
            ccm.append(pixels)
            Image.fromarray(pixels).save(folder / f"current_ccm_{name}.png")
        pixels = np.stack(ccm)
        np.savez_compressed(
            folder / "observation.npz",
            rgb=np.stack(rgb),
            ccm=pixels,
            qpos=q,
            state_names=self.model.state_names,
            seed=42 + cycle,
        )
        np.savez_compressed(folder / "scene.npz", vertices=verts, faces=faces)
        write(folder / "cameras.json", cameras)
        return q

    def views(self, r, task, actual_q, folder=None):
        """Render aligned JPEG, floating-point CCM and visibility for each camera."""
        if not getattr(task.cameras, "_mira_tilt10_installed", False):
            original_update = task.cameras.update_wrist_camera

            def update_wrist(*args, **kwargs):
                original_update(*args, **kwargs)

                pp = self.model.body_poses(r.actual_state(task.robot))
                for nn in ["left_camera", "right_camera"]:
                    mount_camera(_camera(task, nn), nn, pp)

            task.cameras.update_wrist_camera = update_wrist
            task.cameras._mira_tilt10_installed = True
        task.cameras.update_wrist_camera(
            task.robot.left_camera.get_pose(), task.robot.right_camera.get_pose()
        )
        task.scene.update_render()
        verts, faces = scene_mesh(task)
        if self.renderer is None:
            self.renderer = SceneRenderer(self.robot, verts, faces)
            self.faces = faces

            self.current_renderer_audit = configure_capture(
                self.renderer, self.canonical, self.attrs
            )
        else:
            assert np.array_equal(faces, self.faces)
            self.renderer.scene = self.robot.tensor(verts)
        frames = {}
        cameras = {}
        qb = self.robot.tensor(actual_q[None])
        geom = self.renderer.prepare_geometry(qb)
        poses = self.model.body_poses(actual_q)
        for name in CAMS:
            cam = _camera(task, name)
            if name != "head_camera":
                mount_camera(cam, name, poses)
                task.scene.update_render()
            cam.take_picture()
            raw = np.clip(cam.get_picture("Color")[..., :3] * 255, 0, 255).astype(np.uint8)
            ok, jpeg = cv2.imencode(".jpg", raw, [cv2.IMWRITE_JPEG_QUALITY, 95])
            assert ok
            if folder is not None:
                Image.fromarray(raw).save(folder / f"actual_{name}.jpg")
            ext = np.asarray(cam.get_extrinsic_matrix())[:3]
            Cc = np.linalg.inv(np.vstack([ext, [0, 0, 0, 1]]))
            K = np.asarray(cam.get_intrinsic_matrix())
            link = None if name == "head_camera" else name
            mc = MaskCamera(
                K, Cc, 320, 240, link, None if link is None else np.linalg.inv(poses[link]) @ Cc
            )
            with torch.no_grad():
                alpha, color = self.renderer.render(qb, mc, geometry=geom)
            values = np.clip(color[0].cpu().numpy(), 0, 1)
            valid = alpha[0].cpu().numpy() > 1e-6
            values[~valid] = 0
            frames[name] = jpeg, values, valid
            cameras[name] = dict(K=K.tolist(), C=Cc.tolist(), width=320, height=240)
        return frames, cameras, verts, faces
