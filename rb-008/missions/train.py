"""Validate LeRobot episodes and launch the official GR00T N1.7 trainer."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

from .dataset import validate

REVISION = "83485ee431d67abd90f3d7032e917df368bef05f"
BASE = "nvidia/GR00T-N1.7-3B"
BACKBONE = "nvidia/Cosmos-Reason2-2B"
CONFIG = Path(__file__).resolve().with_name("groot_config.py")


def args_for_data(dataset):
    return [
        "--dataset-path",
        str(dataset.resolve()),
        "--embodiment-tag",
        "NEW_EMBODIMENT",
        "--modality-config-path",
        str(CONFIG),
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if min(args.steps, args.batch) < 1:
        parser.error("Positive steps and batch size required")
    if args.resume and (not args.out or not any(args.out.glob("checkpoint-*"))):
        parser.error("No checkpoint in the requested output directory")
    if args.out and args.out.exists() and not args.resume:
        parser.error("Use a new output directory or resume an existing checkpoint")
    repo = args.repo.resolve()
    revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], text=True, cwd=repo
    ).strip()
    if revision != REVISION:
        parser.error(f"Use the tested NVIDIA source revision {REVISION}")
    validate(args.data)
    common = args_for_data(args.data)
    env = {
        **os.environ,
        "PYTHONPATH": str(repo),
        "WANDB_MODE": "disabled",
        "TOKENIZERS_PARALLELISM": "false",
    }
    subprocess.run(
        [sys.executable, "gr00t/data/stats.py", *common], cwd=repo, env=env, check=True
    )
    if args.out is None:
        return
    import torch
    from huggingface_hub import hf_hub_download

    if (
        not torch.cuda.is_available()
        or torch.cuda.get_device_properties(0).total_memory < 39 * 1024**3
    ):
        parser.error("Use the 40 GB or larger fine-tuning profile")
    for model in (BACKBONE, BASE):
        hf_hub_download(repo_id=model, filename="config.json")
    # Decode a complete episode with the upstream loader before loading weights.
    from gr00t.data.dataset.lerobot_episode_loader import LeRobotEpisodeLoader

    from .groot_config import config

    loader = LeRobotEpisodeLoader(args.data, config)
    if len(loader[0]) < 16:
        raise ValueError("No complete 16-action training window")
    command = [
        sys.executable,
        "gr00t/experiment/launch_finetune.py",
        *common,
        "--base-model-path",
        BASE,
        "--num-gpus",
        "1",
        "--global-batch-size",
        str(args.batch),
        "--output-dir",
        str(args.out.resolve()),
        "--max-steps",
        str(args.steps),
        "--save-steps",
        str(min(100, args.steps)),
        "--save-total-limit",
        "2",
        "--dataloader-num-workers",
        "2",
        "--num-shards-per-epoch",
        "8",
    ]
    if args.resume:
        command.append("--resume-from-checkpoint")
    subprocess.run(command, cwd=repo, env=env, check=True)


if __name__ == "__main__":
    main()
