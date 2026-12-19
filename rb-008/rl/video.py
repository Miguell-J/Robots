"""Replay independently simulated trajectories using Robbie's 274 visual meshes."""

import argparse
import json
import subprocess
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .control import DT, MODEL, URDF
from .env import RobbieEnv
from .gait import STEPS, TARGET, rollout

WIDTH, HEIGHT = 1152, 648
FPS = 25


def scene():
    # Split rendering from physics so the decorative meshes cannot change contacts.
    root = ET.parse(URDF).getroot()
    ET.SubElement(
        ET.SubElement(root, "mujoco"),
        "compiler",
        discardvisual="false",
        strippath="false",
        meshdir=str(MODEL),
    )
    spec = mj.MjSpec.from_string(ET.tostring(root, encoding="unicode"))
    spec.worldbody.add_geom(
        name="floor",
        type=mj.mjtGeom.mjGEOM_PLANE,
        size=[0, 0, 0.1],
        rgba=[0.28, 0.32, 0.37, 1],
    )
    for axis in [0, 1]:
        for i in range(-14, 24):
            pos = [0.0, 0.0, 0.0]
            pos[axis] = i / 2
            size = [10.0, 10.0, 0.0001]
            size[axis] = 0.003 if i % 2 else 0.006
            tint = [0.35, 0.40, 0.46, 1] if i or axis else [0.95, 0.65, 0.27, 1]
            spec.worldbody.add_geom(
                type=mj.mjtGeom.mjGEOM_BOX, pos=pos, size=size, rgba=tint, group=2
            )
    m = spec.compile()
    m.vis.global_.offwidth = WIDTH
    m.vis.global_.offheight = HEIGHT
    m.vis.headlight.ambient[:] = 0.52
    m.vis.headlight.diffuse[:] = 0.56
    m.vis.quality.offsamples = 2
    m.geom_rgba[(m.geom_type == mj.mjtGeom.mjGEOM_BOX) & (m.geom_group == 0), 3] = 0
    # URDF uses linear RGB. Apply a display transfer for MuJoCo's fixed pipeline.
    visuals = m.geom_group == 1
    m.geom_rgba[visuals, :3] = np.power(m.geom_rgba[visuals, :3], 1 / 2.2)
    return m


def font(size):
    path = subprocess.check_output(
        ["fc-match", "-f", "%{file}", "sans:bold"], text=True
    )
    return ImageFont.truetype(path, size)


def frames_for_policy(path):
    from stable_baselines3 import PPO

    env = RobbieEnv("walk", max_steps=STEPS)
    agent = PPO.load(path, device="cpu")
    obs, _ = env.reset(seed=8)
    env.command[0] = TARGET
    obs[-3] = TARGET
    frames = []
    for i in range(STEPS):
        action, _ = agent.predict(obs, deterministic=True)
        obs, _, fallen, timeout, _ = env.step(action)
        frames.append((env.data.qpos.copy(), env.contacts.copy()))
        if fallen or timeout:
            break
    env.close()
    return frames


def render(frames, title, output):
    model = scene()
    data = mj.MjData(model)
    cam = mj.MjvCamera()
    mj.mjv_defaultCamera(cam)
    cam.azimuth = 116
    cam.elevation = -23
    cam.distance = 5.0
    big, small = font(25), font(18)
    with (
        mj.Renderer(model, HEIGHT, WIDTH) as renderer,
        subprocess.Popen(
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
                f"{WIDTH}x{HEIGHT}",
                "-r",
                str(FPS),
                "-i",
                "-",
                "-c:v",
                "libx264",
                "-crf",
                "17",
                "-threads",
                "3",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(output),
            ],
            stdin=subprocess.PIPE,
        ) as proc,
    ):
        for i, (pose, feet) in enumerate(frames):
            if i % 2 == 0 and i + 1 != len(frames):
                continue
            data.qpos[:] = pose
            mj.mj_forward(model, data)
            cam.lookat[:] = [pose[0], 0, 0.70]
            renderer.update_scene(data, camera=cam)
            image = Image.fromarray(renderer.render())
            draw = ImageDraw.Draw(image)
            ink = "#111a28"
            gold = "#ffc878"
            draw.rectangle([0, 0, WIDTH, 62], fill=ink)
            draw.rectangle([0, HEIGHT - 60, WIDTH, HEIGHT], fill=ink)
            draw.text((26, 12), "RB-008   /   ROBBIE", font=big, fill=gold)
            draw.text((WIDTH - 26, 14), title, font=big, fill="white", anchor="ra")
            draw.text(
                (24, HEIGHT - 43),
                f"{(i + 1) * DT:04.2f} s      AVANÇO   {pose[0]:+.2f} m      META   {TARGET:.2f} m/s".replace(
                    ".", ","
                ),
                font=small,
                fill="white",
            )
            draw.text((WIDTH - 330, HEIGHT - 43), "CONTATOS", font=small, fill="white")
            for j, touch in enumerate(feet):
                x = WIDTH - 194 + (j % 3) * 37
                y = HEIGHT - 39 + (j // 3) * 18
                draw.ellipse(
                    [x - 6, y - 6, x + 6, y + 6], fill=gold if touch else "#39485c"
                )
            draw.text(
                (WIDTH - 24, HEIGHT - 43),
                f"{sum(feet)} / 6",
                font=small,
                fill=gold,
                anchor="ra",
            )
            draw.rectangle(
                [0, HEIGHT - 63, WIDTH * (i + 1) / len(frames), HEIGHT - 60], fill=gold
            )
            proc.stdin.write(image.tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("Video export failed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--policy", type=Path, help="Trusted local PPO checkpoint")
    source.add_argument("--gait", type=Path)
    parser.add_argument("--generation", type=int, default=0)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new output path")
    if args.policy:
        frames = frames_for_policy(args.policy)
        title = "PPO   /   " + args.policy.stem
    else:
        record = json.loads(args.gait.read_text())
        params = record["history"][args.generation]["params"]
        stats, frames = rollout(params, record=True)
        print(stats, flush=True)
        title = f"SIMULAÇÃO   /   CEM   ·   GERAÇÃO {args.generation:02}   ·   {args.generation * record['population']} AVALIAÇÕES"
    render(frames, title, args.out)


if __name__ == "__main__":
    main()
