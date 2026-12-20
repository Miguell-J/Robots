"""Optimize a parameterized alternating tripod gait by episodic policy search."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco as mj
import numpy as np

from .control import DT
from .env import RobbieEnv

# Frequency (Hz), half stride (m), lift (m), phase lead (rad), stance compression (m).
LOW = np.array([0.5, -0.10, 0.012, -0.60, 0.0])
HIGH = np.array([1.5, 0.14, 0.15, 0.60, 0.045])
INITIAL = np.array([0.80, 0.0, 0.055, 0.0, 0.01])
STD = np.array([0.25, 0.060, 0.032, 0.28, 0.012])
TARGET = 0.25
STEPS = 300


class Tripod:
    """Linearized foot trajectories at the neutral pose, with zero ankle pitch change."""

    def __init__(self, env):
        model, data, feet, velocity_indices, controller = (
            env.model,
            env.data,
            env.feet,
            env.leg_v,
            env.legs,
        )
        jac = np.empty((3, model.nv))
        maps = []
        for i, foot in enumerate(feet):
            mj.mj_jacBody(model, data, jac, None, foot)
            leg = jac[:, velocity_indices[4 * i : 4 * i + 4]]
            maps.append(np.linalg.inv(np.vstack((leg, [0, 1, 1, 1])))[:, [0, 2]])
        self.maps = np.array(maps)
        self.c = controller
        self.phase_offset = np.pi * (np.arange(6) % 2)

    def action(self, t, params):
        freq, stride, lift, lead, push = params
        # L1 R2 L3 and R1 L2 R3 alternate between swing and stance.
        phase = 2 * np.pi * freq * t + self.phase_offset
        x = -stride * np.cos(phase + lead)
        wave = np.sin(phase)
        z = lift * np.maximum(wave, 0) ** 2 - push * np.minimum(wave, 0) ** 2
        q = (self.maps[:, :, 0] * x[:, None] + self.maps[:, :, 1] * z[:, None]).ravel()
        q *= min(1.0, t / 0.5)
        return np.clip(q / np.where(q >= 0, self.c.high, -self.c.low), -1, 1)


def rollout(params, record=False):
    env = RobbieEnv("walk", max_steps=STEPS)
    env.reset(seed=8)
    env.command[0] = TARGET
    policy = Tripod(env)
    frames = []
    scores = []
    speed = []
    peak_speed = peak_effort = 0.0
    for i in range(STEPS):
        _, _, fallen, _, info = env.step(policy.action(i * DT, params))
        peak_speed = max(peak_speed, info["peak_speed"])
        peak_effort = max(peak_effort, info["peak_effort"])
        d = env.data
        if record:
            frames.append((d.qpos.copy(), env.contacts.copy()))
        speed.append(info["vx"])
        # Reward tracking over 0.4 s, penalize vertical bounce, drift and tipping.
        error = np.mean(speed[-20:]) - TARGET
        score = (
            np.exp(-45 * error**2)
            - 2 * d.qvel[2] ** 2
            - 2 * d.qpos[1] ** 2
            - 3 * (1 - info["upright"])
        )
        score -= 0.015 * np.mean((d.qfrc_applied[env.v] / env.controller.effort) ** 2)
        scores.append(score)
        if fallen:
            break
    stats = dict(
        score=float(sum(scores) / STEPS - 2 * fallen - 2 * (peak_speed > 1)),
        peak_speed_fraction=peak_speed,
        peak_effort_fraction=peak_effort,
        x_m=float(d.qpos[0]),
        y_m=float(d.qpos[1]),
        elapsed_s=float(d.time),
        fallen=fallen,
        params=list(map(float, params)),
    )
    env.close()
    return stats, frames


def evaluate(params):
    return rollout(params)[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=8)
    parser.add_argument("--generations", type=int, default=8)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    mean, std = INITIAL.copy(), STD.copy()
    history = [evaluate(mean)]
    with args.out.open("x") as f, ProcessPoolExecutor(args.workers) as pool:
        for generation in range(args.generations):
            population = np.clip(rng.normal(mean, std, (16, len(mean))), LOW, HIGH)
            results = sorted(
                pool.map(evaluate, population),
                key=lambda item: item["score"],
                reverse=True,
            )
            elite = np.array([r["params"] for r in results[:4]])
            mean = elite.mean(axis=0)
            std = np.maximum(elite.std(axis=0), 0.06 * STD)
            history.append(max(history[-1], results[0], key=lambda r: r["score"]))
            print(generation + 1, history[-1], flush=True)
        json.dump(
            dict(
                seed=args.seed,
                target_m_s=TARGET,
                population=16,
                elite=4,
                history=history,
            ),
            f,
            indent=2,
        )
        f.write("\n")


if __name__ == "__main__":
    main()
