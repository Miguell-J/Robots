"""Reach, articulate and lift a guided load. All success checks use MuJoCo state."""

import numpy as np

from .body import ARMS, SIDES, UPPER, Body
from .planner import TASKS
from .skills import approach, reach

VERBS = ("touch", "point", "close", "open", "lift", "lower")
TASK_LIST = tuple((verb, side) for verb in VERBS for side in SIDES)


def instruction(verb, side):
    return {
        "touch": TASKS[side],
        "point": f"Press the {side} orange target with the {side} index finger only.",
        "close": f"Curl the fingers of the {side} hand.",
        "open": f"Open the {side} hand.",
        "lift": f"Lift and hold the green handle with the {side} fingers.",
        "lower": f"Lower the handle and release it with the {side} hand.",
    }[verb]


INSTRUCTIONS = [instruction(*task) for task in TASK_LIST]
CURL = np.array([-0.85, -1.05, -0.8] * 4 + [0.44, -0.6])
DEFAULT_GRIP = 0.71


def hand_slice(side):
    start = 14 * SIDES.index(side)
    return slice(start, start + 14)


def hand_goal(verb, side, grip=DEFAULT_GRIP):
    angles = np.zeros(28)
    active = angles[hand_slice(side)]
    if verb in ("close", "point", "lift"):
        active[:] = CURL * (grip if verb == "lift" else 1.0)
        if verb == "point":
            active[:3] = 0.0
    return angles


def advance(body, command):
    command = np.asarray(command)
    if command.shape != (len(UPPER),) or not np.isfinite(command).all():
        raise ValueError("Expected 42 finite joint targets")
    for _ in range(2):
        body.step(command[:14], command[14:])


def handle_trial(body, verb, side, policy=None, observe=None, grip=DEFAULT_GRIP):
    """Run a single instruction. A policy never receives target angles or simulator object state."""
    if (verb, side) not in TASK_LIST:
        raise ValueError("Unknown task")
    is_reach = verb in ("touch", "point")
    body.touched.clear()
    body.contacts.clear()
    active = hand_slice(side)
    other = hand_slice(SIDES[1 - SIDES.index(side)])
    start = np.concatenate([body.target[:14], body.target[17:]])
    if policy is None:
        goal = np.zeros(len(UPPER))
        if is_reach:
            goal[:14] = reach(body, side, "index" if verb == "point" else "middle")
        goal[14:] = hand_goal(verb, side, grip)
    hold = 0
    max_height = 0.0
    min_hold = 0.006
    initial_height = float(body.data.joint("travel").qpos[0]) if body.rail else 0.0
    initial = body.upper_state()[14:][active]
    height = initial_height
    contact_digits = set()
    for frame in range(70 if is_reach else 44):
        if policy is None:
            u = min(1.0, (frame + 1) / (45 if is_reach else 25))
            command = start + (goal - start) * (0.5 - 0.5 * np.cos(np.pi * u))
            if is_reach:
                command[14:] = goal[14:] * min(1.0, (frame + 1) / 26)
        else:
            command = policy(body, instruction(verb, side))
        if observe:
            observe(body, command)
        advance(body, command)
        if body.rail:
            height = float(body.data.joint("travel").qpos[0])
            max_height = max(max_height, height)
            contact_digits.update(body.gripping)
            hold = hold + 1 if height >= min_hold and body.gripping else 0
        if is_reach and body.touched:
            break
    state = body.upper_state()
    fingers = state[14:][active]
    other_error = float(np.max(abs(state[14:][other])))
    error = float(np.max(abs(fingers - hand_goal(verb, side, grip)[active])))
    if is_reach:
        ok = body.touched == {side}
        if verb == "point":
            ok &= body.contacts == {f"{side}_index_3"} and error < 0.25
        else:
            ok &= error < 0.25
    elif verb == "lift":
        ok = initial_height < 0.002 and hold >= 8 and np.mean(-fingers[:12]) > 0.25
    elif verb == "lower":
        ok = (
            initial_height >= min_hold
            and height < 0.002
            and not body.gripping
            and error < 0.15
        )
    else:
        ok = error < 0.18 and (verb != "open" or np.mean(-initial[:12]) > 0.5)
    if not is_reach:
        ok &= not body.touched and max(abs(state[:14])) < 0.16
    return dict(
        task=verb,
        side=side,
        success=bool(ok and other_error < 0.15),
        contacts=sorted(body.contacts),
        handle_contacts=sorted(contact_digits),
        finger_error_rad=error,
        other_hand_rad=other_error,
        height_m=height if body.rail else None,
        peak_height_m=max_height,
        hold_frames=hold,
        peak_speed=float(body.peak_speed),
        peak_effort=float(body.peak_effort),
    )


def neutral(body):
    start = np.concatenate([body.target[:14], body.target[17:]])
    for i in range(55):
        advance(body, start * (0.5 + 0.5 * np.cos(np.pi * min(1.0, (i + 1) / 43))))
    if max(abs(body.upper_state())) > 0.04:
        raise RuntimeError("Failed to return to neutral")


def prepare(verb, side, case, grip=DEFAULT_GRIP):
    rail = (side, case["mass"]) if verb in ("lift", "lower") else None
    distance = case["distance"] if verb in ("touch", "point") else 0.0
    body = Body(distance, rail, case["shift"])
    if rail:
        for _ in range(15):
            body.step(np.zeros(len(ARMS)))
    else:
        approach(body, distance)
    if body.touched or body.gripping:
        raise RuntimeError("Contact before instruction")
    if verb in ("open", "lower"):
        prior = "close" if verb == "open" else "lift"
        if not handle_trial(body, prior, side, grip=grip)["success"]:
            raise RuntimeError(f"Failed to prepare {prior}")
    return body
