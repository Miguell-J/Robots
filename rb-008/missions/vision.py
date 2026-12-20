"""Reuse one visual scene per recording, outside the control loop."""

import subprocess
from pathlib import Path

import mujoco as mj
import numpy as np

from .body import SIDES, scene

FPS = 25
W, H = 336, 224


class Camera:
    def __init__(self, overview=False, rail=None):
        self.model = m = scene(visuals=True, rail=rail)
        self.data = mj.MjData(m)
        self.focus = None
        self.view = "front"
        self.width, self.height = W, H
        if overview:
            self.width, self.height = 960, 540
            m.vis.global_.offwidth = self.width
            m.vis.global_.offheight = self.height
            self.view = mj.MjvCamera()
            mj.mjv_defaultCamera(self.view)
            self.view.azimuth = 116
            self.view.elevation = -22
            self.view.distance = 4.7
        self.renderer = mj.Renderer(m, self.height, self.width)

    def frame(self, pose, distance):
        m, d = self.model, self.data
        for side in SIDES:
            m.geom(side + "_pad").pos[0] = distance + 0.938
        d.qpos[:] = pose
        mj.mj_forward(m, d)
        if self.view != "front":
            self.view.lookat[:] = (
                self.focus if self.focus is not None else [distance / 2, 0, 0.80]
            )
        self.renderer.update_scene(d, camera=self.view)
        return self.renderer.render()

    def save(self, path, poses, distance):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with subprocess.Popen(
            [
                "ffmpeg",
                "-v",
                "error",
                "-n",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                f"{self.width}x{self.height}",
                "-r",
                str(FPS),
                "-i",
                "-",
                "-c:v",
                "libx264",
                "-crf",
                "17",
                "-threads",
                "2",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(path),
            ],
            stdin=subprocess.PIPE,
        ) as proc:
            for pose in poses:
                proc.stdin.write(np.ascontiguousarray(self.frame(pose, distance)))
            proc.stdin.close()
            if proc.wait():
                raise RuntimeError("Encoding failed")

    def close(self):
        self.renderer.close()
