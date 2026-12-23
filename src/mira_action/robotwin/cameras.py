"""Head and wrist calibration for the tilt10 split."""

import numpy as np

from ..protocol import TILT
from .render import configure_renderer
from .runtime import _camera


def overhead(task, case):
    import sapien

    spec = TILT["head"][case["camera"]]
    cam = _camera(task, "head_camera")
    K = np.asarray(cam.get_intrinsic_matrix()).copy()
    K[0, 0] *= spec["focal_scale"]
    K[1, 1] *= spec["focal_scale"]
    p = np.array(spec["position"], dtype=float)
    forward = np.array(spec["lookat"], dtype=float) - p
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0, 0, 1])
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    cv = np.eye(4)
    cv[:3, :3] = np.stack([right, down, forward], 1)
    cv[:3, 3] = p
    pose = cv.copy()
    pose[:3, :3] = cv[:3, :3] @ np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]])
    cam.entity.set_pose(sapien.Pose(pose))
    cam.set_perspective_parameters(
        0.01, 100, *map(float, [K[0, 0], K[1, 1], K[0, 2], K[1, 2]]), 0.0
    )
    return dict(K=K.tolist(), C=cv.tolist(), width=320, height=240)


WRIST = TILT["wrist"]


def configure_capture(renderer, canonical, attrs):

    configure_renderer(renderer, canonical, attrs)
    original = renderer.render

    def local_render(q, camera, **kwargs):
        previous = renderer.scene_attributes
        renderer.scene_attributes = renderer.view_attributes.get(camera.link, previous)
        try:
            return original(q, camera, **kwargs)
        finally:
            renderer.scene_attributes = previous

    renderer.render = local_render
    return dict(
        policy="tilt10-gripper",
        camera="tilt10_55",
        full_scene_occludes=True,
        future_geometry_used=False,
    )


def mount_camera(cam, name, poses):
    import sapien

    p = np.array(WRIST["position"])
    f = np.array(WRIST["lookat"]) - p
    f /= np.linalg.norm(f)
    left = np.cross([0, 0, 1.0], f)
    left /= np.linalg.norm(left)
    up = np.cross(f, left)
    local = np.eye(4)
    local[:3, :3] = np.stack([f, left, up], 1)
    local[:3, 3] = p
    T = np.asarray(poses[WRIST["links"][name]]) @ local
    K = np.asarray(cam.get_intrinsic_matrix()).copy()
    K[0, 0] = K[1, 1] = TILT["height"] / 2 / np.tan(np.deg2rad(WRIST["vertical_fov_deg"]) / 2)
    cam.entity.set_pose(sapien.Pose(T))
    cam.set_perspective_parameters(
        0.01, 100, *map(float, [K[0, 0], K[1, 1], K[0, 2], K[1, 2]]), 0.0
    )
