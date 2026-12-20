"""Run a finite, verifiable mission in MuJoCo."""

import argparse
import json
from pathlib import Path

from .body import Body
from .planner import ArmPolicy, plan_with_qwen, validate_plan
from .skills import approach, touch
from .vision import Camera


def execute(body, targets, policy=None):
    targets = validate_plan(json.dumps({"targets": targets}))
    approach(body, body.distance)
    if body.touched:
        raise RuntimeError("Contact before reaching station")
    completed = [touch(body, side, policy) for side in targets]
    return dict(
        completed=completed,
        station_m=body.distance,
        x_m=float(body.data.qpos[0]),
        y_m=float(body.data.qpos[1]),
        elapsed_s=float(body.data.time),
        peak_speed_fraction=body.peak_speed,
        peak_effort_fraction=body.peak_effort,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--distance", type=float, choices=[0, 0.3, 0.5, 0.75, 1.0], default=0.5
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--targets", nargs="+", choices=["left", "right"])
    source.add_argument(
        "--request", help="Use Qwen to translate a natural-language request"
    )
    parser.add_argument(
        "--checkpoint", type=Path, help="Fine-tuned local GR00T checkpoint"
    )
    parser.add_argument("--video", type=Path)
    args = parser.parse_args()
    body = Body(args.distance)
    if args.video:
        if args.video.exists():
            parser.error("Video path already exists")
        body.record = []
    camera = Camera() if args.request is not None or args.checkpoint else None
    try:
        targets = args.targets
        if args.request is not None:
            targets = plan_with_qwen(
                args.request, camera.frame(body.data.qpos, body.distance)
            )
        controller = None
        if args.checkpoint:
            from gr00t.data.embodiment_tags import EmbodimentTag
            from gr00t.policy import Gr00tPolicy

            model = Gr00tPolicy(
                model_path=str(args.checkpoint),
                embodiment_tag=EmbodimentTag.NEW_EMBODIMENT,
                device="cuda:0",
                strict=True,
            )
            controller = ArmPolicy(model, camera)
        print(json.dumps(execute(body, targets, controller), indent=2), flush=True)
    finally:
        if camera:
            camera.close()
        if args.video and len(body.record) > 1:
            overview = Camera(overview=True)
            try:
                overview.save(args.video, body.record[1::2], body.distance)
            finally:
                overview.close()


if __name__ == "__main__":
    main()
