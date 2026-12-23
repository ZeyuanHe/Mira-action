"""Videos are diagnostics and never trigger a new randomized observation."""

from pathlib import Path

import av
import cv2
import numpy as np

from .runtime import _camera


class VideoSet:
    def __init__(self, output, names, width, height, fps):
        self.writers = {}
        for name in names:
            container = av.open(str(Path(output) / f"{name}.mp4"), "w")
            stream = container.add_stream("libx264", rate=max(1, round(fps)))
            stream.width, stream.height, stream.pix_fmt = width, height, "yuv420p"
            stream.options = {"crf": "18"}
            self.writers[name] = (container, stream)

    def write(self, name, image):
        container, stream = self.writers[name]
        frame = av.VideoFrame.from_ndarray(np.asarray(image, np.uint8), format="rgb24")
        container.mux(stream.encode(frame))

    def close(self):
        for container, stream in self.writers.values():
            container.mux(stream.encode())
            container.close()


def mosaic(frames):
    return np.concatenate(
        [
            cv2.resize(frames[0], (320, 256)),
            np.concatenate(
                [cv2.resize(frames[1], (160, 128)), cv2.resize(frames[2], (160, 128))], axis=1
            ),
        ],
        axis=0,
    )


class RGBRecorder:
    def __init__(self, path, fps=15):
        import imageio.v2 as imageio

        self.writer = imageio.get_writer(
            str(path),
            fps=fps,
            codec="libx264",
            quality=8,
            macro_block_size=1,
            ffmpeg_log_level="error",
        )
        self.frames = 0

    def add(self, task):

        task.cameras.update_wrist_camera(
            task.robot.left_camera.get_pose(), task.robot.right_camera.get_pose()
        )
        task.scene.update_render()
        values = []
        for name in ["head_camera", "left_camera", "right_camera"]:
            camera = _camera(task, name)
            camera.take_picture()
            values.append(
                np.clip(camera.get_picture("Color")[..., :3] * 255, 0, 255).astype(np.uint8)
            )
        self.writer.append_data(mosaic(values))
        self.frames += 1

    def close(self):
        self.writer.close()


def predictions(folder):
    import imageio.v2 as imageio

    with np.load(Path(folder) / "prediction.npz", allow_pickle=False) as z:
        for key, name in [("video", "predicted_rgb.mp4"), ("ccm_video", "predicted_ccm.mp4")]:
            imageio.mimwrite(
                str(Path(folder) / name),
                z[key],
                fps=15 / 4,
                codec="libx264",
                quality=9,
                macro_block_size=1,
                ffmpeg_log_level="error",
            )
