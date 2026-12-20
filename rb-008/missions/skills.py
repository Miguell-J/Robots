"""Bounded skills. All completion checks use measured state or contacts."""

import json

import mujoco as mj
import numpy as np

from rl.control import DT, MODEL
from rl.gait import Tripod


def approach(body, distance):
    d = body.data
    params = json.loads((MODEL.parent / "media/gait.json").read_text())["history"][-1][
        "params"
    ]
    gait = Tripod(body)
    for i in range(400):
        remaining = distance - d.qpos[0]
        if remaining < 0.03:
            break
        body.legs.set_action(
            gait.action(i * DT, params) * min(1, max(0.32, remaining / 0.13))
        )
        body.step(np.zeros(14))
    else:
        raise RuntimeError("Could not reach station in time")
    for _ in range(60):
        body.legs.set_action(np.zeros(24))
        body.step(np.zeros(14))
    if (
        abs(distance - d.qpos[0]) > 0.05
        or abs(d.qpos[1]) > 0.07
        or np.linalg.norm(d.qvel[:3]) > 0.03
    ):
        raise RuntimeError("Base outside station tolerance")


def reach(body, side, fingertip="middle"):
    """Damped least squares for the fingertip, using a separate kinematic copy."""
    m = body.model
    d = mj.MjData(m)
    d.qpos[:] = body.data.qpos
    hand = m.body(f"{side}_{fingertip}_3")
    pad = body.data.geom(side + "_pad").xpos
    active = slice(0, 7) if side == "left" else slice(7, 14)
    q, v = body.q[active], body.v[active]
    d.qpos[q] = [0, 0, 0, -0.76, 0, 0, 0]
    jac = np.empty((3, m.nv))
    goal = pad - np.array([0.038, 0, 0])
    for _ in range(18):
        mj.mj_forward(m, d)
        point = d.geom_xpos[hand.geomadr[0]]
        error = goal - point
        if np.linalg.norm(error) < 0.002:
            command = np.zeros(14)
            command[active] = d.qpos[q]
            return command
        mj.mj_jac(m, d, jac, None, point, hand.id)
        J = jac[:, v]
        delta = J.T @ np.linalg.solve(J @ J.T + 0.001 * np.eye(3), error)
        d.qpos[q] = np.clip(d.qpos[q] + delta, body.low[active], body.high[active])
    raise RuntimeError("Unreachable target")


def touch(body, side, policy=None, observe=None):
    """Execute a reach until first contact. Return to neutral under PD control."""
    body.touched.clear()
    if policy is None:
        goal = reach(body, side)
    for i in range(70):
        if policy is None:
            # One recorded target is held for two 50 Hz control ticks.
            command = goal * (1 - np.cos(np.pi * min((i + 1) / 45, 1))) / 2
        else:
            command = policy(body, side)
        if observe:
            observe(body, command)
        for _ in range(2):
            body.step(command)
        if body.touched:
            break
    if body.touched != {side}:
        raise RuntimeError(f"Expected contact with {side}, measured {body.touched}")
    start = body.target[:14].copy()
    for i in range(110):
        body.step(start * (1 + np.cos(np.pi * min((i + 1) / 85, 1))) / 2)
    if body.touched != {side} or np.max(abs(body.state())) > 0.04:
        raise RuntimeError("Could not return to neutral")
    return side
