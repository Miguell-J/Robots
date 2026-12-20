"""Closed-loop, held-out checks with no teacher fallback during policy execution."""

import argparse
import random
from pathlib import Path

import numpy as np

from .body import SIDES, UPPER
from .colab import report
from .dexterity import handle_trial, neutral, prepare
from .planner import LANGUAGE
from .practice import configure
from .vision import Camera

# Distances, shifts, lighting and masses held out of v2 demonstrations.
TESTS = (
    dict(distance=0.5, shift=(0.0, 0.0), mass=0.042, light=1.0),
    dict(distance=0.43, shift=(-0.009, 0.008), mass=0.052, light=0.88),
    dict(distance=0.79, shift=(0.009, -0.008), mass=0.058, light=1.13),
)


class UpperPolicy:
    def __init__(self, model, camera):
        self.model = model
        self.camera = camera
        self.queue = []
        self.previous = None

    def __call__(self, body, task):
        if task != self.previous or not self.queue:
            obs = {
                "video": {
                    "front": self.camera.frame(body.data.qpos, body.distance)[
                        None, None
                    ]
                },
                "state": {"arms": body.upper_state()[None, None]},
                "language": {LANGUAGE: [[task]]},
            }
            prediction, _ = self.model.get_action(obs)
            chunk = np.asarray(prediction["arms"])
            if chunk.shape != (1, 16, len(UPPER)) or not np.isfinite(chunk).all():
                raise ValueError("Invalid shape or nonfinite GR00T action")
            self.previous = task
            self.queue = list(chunk[0, :4])
        raw = self.queue.pop(0)
        command = np.clip(
            raw, np.r_[body.low, body.hand_low], np.r_[body.high, body.hand_high]
        )
        if max(abs(raw - command)) > 0.12:
            raise ValueError("Prediction outside the permitted joint envelope")
        return command


def sequences():
    for side in SIDES:
        other = SIDES[1 - SIDES.index(side)]
        yield (("touch", side), ("touch", other))
        yield (("point", side),)
        yield (("close", side), ("open", side))
        yield (("lift", side), ("lower", side))


def trial(plan, case, model, grip, video=None):
    verb, side = plan[0]
    body = prepare(verb, side, case, grip)
    initial = body.data.time
    if video:
        body.record = []
    camera = Camera(rail=body.rail) if model is not None else None
    commands = []
    result = dict(success=False, commands=commands, plan=plan, scenario=case)
    try:
        if camera:
            configure(camera, body, case["light"])
        policy = UpperPolicy(model, camera) if camera else None
        for task, hand in plan:
            check = handle_trial(body, task, hand, policy=policy, grip=grip)
            commands.append(check)
            if not check["success"]:
                break
            if task in ("point", "touch"):
                neutral(body)
        else:
            result["success"] = True
    except (ValueError, RuntimeError) as error:
        if "out of memory" in str(error).lower():
            raise
        result["error"] = str(error)[:300]
    finally:
        if camera:
            camera.close()
    result["duration"] = float(body.data.time - initial)
    if video and len(body.record) > 1:
        overview = Camera(overview=True, rail=body.rail)
        try:
            configure(
                overview,
                body,
                case["light"],
                side if verb in ("close", "lift") else None,
            )
            overview.save(video, body.record[1::2], body.distance)
            result["video"] = video.name
        finally:
            overview.close()
    return result


def grade(rows):
    groups = ("touch", "point", "close", "lift")
    by_task = {
        verb: sum(r["success"] for r in rows if r["plan"][0][0] == verb)
        for verb in groups
    }
    # Keep the original station and both orders as mandatory regression tests.
    regression = [
        r for r in rows if r["plan"][0][0] == "touch" and r["scenario"] == TESTS[0]
    ]
    qualified = (
        len(rows) == 24
        and len(regression) == 2
        and all(r["success"] for r in regression)
        and all(n >= 5 for n in by_task.values())
        and not any("error" in r for r in rows)
    )
    return dict(
        passed=sum(r["success"] for r in rows),
        total=len(rows),
        by_task=by_task,
        qualified=qualified,
    )


def evaluate(folder, grip, checkpoint=None):
    folder.mkdir(parents=True, exist_ok=False)
    model = None
    if checkpoint is not None:
        import torch
        from gr00t.data.embodiment_tags import EmbodimentTag
        from gr00t.policy import Gr00tPolicy

        random.seed(8)
        np.random.seed(8)
        torch.manual_seed(8)
        model = Gr00tPolicy(
            embodiment_tag=EmbodimentTag.NEW_EMBODIMENT,
            model_path=str(checkpoint),
            device="cuda:0",
            strict=True,
        )
    rows = []
    controller = "GR00T" if model is not None else "reference"
    for i, case in enumerate(TESTS):
        for plan in sequences():
            verb, side = plan[0]
            video = folder / f"{verb}-{side}.mp4" if i == 0 else None
            row = trial(plan, case, model, grip, video)
            rows.append(row)
            report(folder / "trials.json", controller=controller, trials=rows)
            print(
                controller,
                i,
                verb,
                side,
                row["success"],
                row.get("error", ""),
                flush=True,
            )
    if not any(r["commands"] for r in rows):
        raise RuntimeError("No valid predictions. Inspect trials.json.")
    summary = grade(rows)
    report(folder / "results.json", controller=controller, **summary)
    print(f"{controller} — {summary['passed']}/{len(rows)} sequências. {folder}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--grip", type=float, required=True)
    args = parser.parse_args()
    evaluate(args.out, args.grip, args.checkpoint)
