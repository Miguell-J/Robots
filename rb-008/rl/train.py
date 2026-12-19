"""Train PPO on CPU or CUDA and record the simulator inputs."""

import argparse
import json
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv

from .control import DT, JOINTS, MODEL, STATICS, SUBSTEPS, URDF
from .env import RobbieEnv

ROLLOUT = 256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("stand", "walk"), default="stand")
    parser.add_argument(
        "--steps",
        type=int,
        default=65536,
        help="Minimum steps, rounded up to a multiple of 256 * envs",
    )
    parser.add_argument(
        "--out", type=Path, required=True, help="New directory for this run"
    )
    parser.add_argument("--seed", type=int, default=8)
    parser.add_argument("--envs", type=int, default=1)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--checkpoint-every", type=int, default=32768)
    parser.add_argument(
        "--resume", type=Path, help="Trusted PPO zip with matching task and environment"
    )
    args = parser.parse_args()
    if min(args.steps, args.envs, args.checkpoint_every) < 1 or args.seed < 0:
        parser.error(
            "steps, envs and checkpoint interval must be positive and seed nonnegative"
        )
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("No CUDA device detected")
    torch.set_num_threads(1)
    with RobbieEnv(args.task) as sample:
        check_env(sample)
    args.out.mkdir(exist_ok=False, parents=True)
    env = make_vec_env(
        RobbieEnv,
        n_envs=args.envs,
        seed=args.seed,
        env_kwargs={"task": args.task},
        vec_env_cls=SubprocVecEnv if args.envs > 1 else None,
    )
    try:
        train(args, env)
    finally:
        env.close()


def train(args, env):
    files = (URDF, STATICS, *sorted(Path(__file__).resolve().parent.glob("*.py")))
    manifest = {
        "robot": "rb-008",
        "task": args.task,
        "seed": args.seed,
        "requested_steps": args.steps,
        "dt": DT,
        "substeps": SUBSTEPS,
        "joints": JOINTS,
        "versions": {
            p: version(p)
            for p in ("gymnasium", "mujoco", "numpy", "torch", "stable-baselines3")
        },
        "sha256": {
            str(p.relative_to(MODEL.parent)): sha256(p.read_bytes()).hexdigest()
            for p in files
        },
    }
    if args.resume:
        agent = PPO.load(args.resume, env=env, device=args.device, seed=args.seed)
        manifest["resume_sha256"] = sha256(args.resume.read_bytes()).hexdigest()
    else:
        agent = PPO(
            "MlpPolicy",
            env,
            device=args.device,
            seed=args.seed,
            n_steps=ROLLOUT,
            batch_size=64,
            verbose=1,
        )
    manifest.update(
        envs=args.envs, device=str(agent.device), initial_steps=agent.num_timesteps
    )
    record = args.out / "run.json"
    record.write_text(json.dumps(manifest, indent=2) + "\n")
    callback = CheckpointCallback(
        save_freq=max(1, args.checkpoint_every // args.envs),
        save_path=str(args.out),
        name_prefix="robbie",
    )
    agent.learn(
        total_timesteps=args.steps,
        callback=callback,
        reset_num_timesteps=args.resume is None,
    )
    agent.save(args.out / "policy.zip")
    manifest["steps"] = agent.num_timesteps
    record.write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
