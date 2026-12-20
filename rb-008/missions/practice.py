"""Simulated demonstrations for the 42-channel GR00T policy."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .body import SIDES, UPPER
from .dataset import metadata, validate, write_episode
from .dexterity import (
    DEFAULT_GRIP,
    INSTRUCTIONS,
    TASK_LIST,
    handle_trial,
    neutral,
    prepare,
)
from .vision import Camera

ROUNDS = 12


def cases():
    for k in range(ROUNDS):
        yield dict(
            distance=round(0.32 + 0.052 * k, 3),
            shift=(0.012 * ((k % 3) - 1), 0.015 * (((k // 3) % 3) - 1)),
            mass=0.04 + 0.005 * (k % 5),
            light=0.75 + 0.09 * (k % 6),
        )


def configure(camera, body, light, focus=None):
    m = camera.model
    for side in SIDES:
        m.geom(side + "_pad").pos[:] = body.model.geom(side + "_pad").pos
    m.vis.headlight.ambient[:] = 0.55 * light
    if focus:
        sign = 1 if focus == "left" else -1
        camera.focus = [0.71, sign * 0.32, 0.71]
        camera.view.azimuth = 120 if sign == 1 else -120
        camera.view.distance = 0.61
        camera.view.elevation = -14


def practice(grip, output=None, rounds=ROUNDS):
    cameras = {}
    episodes = []
    offset = 0
    try:
        for k, case in enumerate(list(cases())[:rounds]):
            for task, (verb, side) in enumerate(TASK_LIST):
                body = prepare(verb, side, case, grip)
                poses, states, actions = [], [], []

                def record(robot, command):
                    poses.append(robot.data.qpos.copy())
                    states.append(robot.upper_state())
                    actions.append(command.astype(np.float32))

                result = handle_trial(body, verb, side, observe=record, grip=grip)
                if not result["success"]:
                    raise RuntimeError(f"Failed demonstration {k} {result}")
                if verb in ("touch", "point"):
                    neutral(body)
                if output:
                    key = side if body.rail else "free"
                    if key not in cameras:
                        cameras[key] = Camera(rail=body.rail)
                    cam = cameras[key]
                    configure(cam, body, case["light"])
                    episode = write_episode(
                        output,
                        cam,
                        len(episodes),
                        offset,
                        body.distance,
                        poses,
                        states,
                        actions,
                        task,
                        INSTRUCTIONS[task],
                    )
                    offset += episode["length"]
                    episodes.append(episode)
            print(f"Demonstrações verificadas — {(k + 1) * len(TASK_LIST)}", flush=True)
    finally:
        for camera in cameras.values():
            camera.close()
    if output:
        metadata(output, episodes, UPPER, INSTRUCTIONS)
        validate(output, UPPER, INSTRUCTIONS)
        (output / "meta/scenarios.json").write_text(
            json.dumps(dict(grip=grip, cases=list(cases())[:rounds]), indent=2)
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--grip", type=float, default=DEFAULT_GRIP)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Use an empty destination")
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=args.out.parent) as tmp:
        practice(args.grip, Path(tmp))
        Path(tmp).rename(args.out)


if __name__ == "__main__":
    main()
