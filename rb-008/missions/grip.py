"""Episodic search for the curl amplitude of the guided lift demonstrator."""

import argparse
from pathlib import Path

import numpy as np

from .colab import report
from .dexterity import DEFAULT_GRIP, handle_trial, prepare

MASSES = (0.040, 0.045, 0.050, 0.055, 0.060)


def score(gain):
    heights = []
    for mass in MASSES:
        case = dict(mass=mass, distance=0.0, shift=(0.0, 0.0))
        body = prepare("lift", "left", case)
        try:
            lift = handle_trial(body, "lift", "left", grip=gain)
            release = handle_trial(body, "lower", "left", grip=gain)
        except RuntimeError:
            return -1.0
        if not lift["success"] or not release["success"]:
            return -1.0
        heights.append(lift["height_m"])
    return min(heights)


def optimize(evaluate=score):
    rng = np.random.default_rng(8)
    best = DEFAULT_GRIP
    value = evaluate(best)
    history = [dict(gain=best, min_height_m=value)]
    mean, std = best, 0.055
    for _ in range(3):
        population = np.clip(rng.normal(mean, std, 6), 0.62, 0.85)
        ranked = sorted(
            ((evaluate(float(g)), float(g)) for g in population), reverse=True
        )
        elite = [g for _, g in ranked[:2]]
        mean, std = np.mean(elite), max(np.std(elite), 0.006)
        if ranked[0][0] > value:
            value, best = ranked[0]
        history.append(dict(gain=best, min_height_m=value))
        print(f"Busca de flexão — pior elevação {value * 1000:.1f} mm", flush=True)
    if value <= 0:
        raise RuntimeError("No valid lift and release controller")
    return dict(gain=best, history=history, masses_kg=MASSES, seed=8)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    report(parser.parse_args().out, **optimize())
