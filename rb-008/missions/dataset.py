"""Collect first-person reach demonstrations in GR00T LeRobot v2 layout."""

import argparse
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .body import ARMS, SIDES, Body
from .planner import LANGUAGE, TASKS
from .skills import approach, touch
from .vision import FPS, Camera, H, W

CAM = "observation.images.front"
DATA = "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
VIDEO = "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"


def files(root, index):
    fields = dict(episode_chunk=index // 1000, video_key=CAM, episode_index=index)
    return root / DATA.format(**fields), root / VIDEO.format(**fields)


def collect(directory, cam, index, offset, distance):
    body = Body(distance)
    approach(body, distance)
    side = SIDES[index % 2]
    poses, states, actions = [], [], []

    def record(robot, command):
        poses.append(robot.data.qpos.copy())
        states.append(robot.state())
        actions.append(command.astype(np.float32))

    touch(body, side, observe=record)
    return write_episode(
        directory,
        cam,
        index,
        offset,
        distance,
        poses,
        states,
        actions,
        index % 2,
        TASKS[side],
    )


def write_episode(
    directory,
    cam,
    index,
    offset,
    distance,
    poses,
    states,
    actions,
    task_id,
    instruction,
):
    width = len(states[0])
    table_path, video_path = files(directory, index)
    cam.save(video_path, poses, distance)
    n = len(poses)
    rows = {
        "observation.state": pa.array(states, type=pa.list_(pa.float32(), width)),
        "action": pa.array(actions, type=pa.list_(pa.float32(), width)),
        "timestamp": np.arange(n, dtype=np.float32) / FPS,
        "frame_index": np.arange(n),
        "episode_index": np.full(n, index),
        "index": np.arange(offset, offset + n),
        "task_index": np.full(n, task_id),
        LANGUAGE: np.full(n, task_id),
        "next.done": np.arange(n) == n - 1,
    }
    table_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(rows), table_path)
    return dict(episode_index=index, tasks=[instruction], length=n, station_m=distance)


def metadata(root, episodes, joints=ARMS, instructions=None):
    meta = root / "meta"
    meta.mkdir()
    instructions = instructions or [TASKS[s] for s in SIDES]
    tasks = [dict(task_index=i, task=s) for i, s in enumerate(instructions)]
    for name, records in [("episodes", episodes), ("tasks", tasks)]:
        (meta / f"{name}.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in records)
        )
    features = {
        k: dict(dtype="int64", shape=[1], names=None)
        for k in ["frame_index", "episode_index", "index", "task_index", LANGUAGE]
    }
    features["timestamp"] = dict(dtype="float32", shape=[1], names=None)
    features["next.done"] = dict(dtype="bool", shape=[1], names=None)
    for key in ("observation.state", "action"):
        features[key] = dict(dtype="float32", shape=[len(joints)], names=joints)
    features[CAM] = dict(
        dtype="video",
        shape=[H, W, 3],
        names=["height", "width", "channels"],
        info={
            "video.fps": FPS,
            "video.height": H,
            "video.width": W,
            "video.channels": 3,
            "video.codec": "h264",
            "video.pix_fmt": "yuv420p",
            "video.is_depth_map": False,
            "has_audio": False,
        },
    )
    n = len(episodes)
    info = dict(
        codebase_version="v2.0",
        robot_type="rb-008",
        total_episodes=n,
        total_frames=sum(e["length"] for e in episodes),
        total_tasks=len(tasks),
        total_videos=n,
        total_chunks=(n + 999) // 1000,
        chunks_size=1000,
        fps=FPS,
        splits={"train": f"0:{n}"},
        data_path=DATA,
        video_path=VIDEO,
        features=features,
    )
    arm = {"arms": {"start": 0, "end": len(joints)}}
    modality = {
        "state": arm,
        "action": arm,
        "video": {"front": {"original_key": CAM}},
        "annotation": {"human.task_description": {}},
    }
    for name, data in [("info", info), ("modality", modality)]:
        (meta / f"{name}.json").write_text(json.dumps(data, indent=2) + "\n")


def validate(root, joints=ARMS, instructions=None):
    instructions = instructions or [TASKS[s] for s in SIDES]
    meta = root / "meta"
    info = json.loads((meta / "info.json").read_text())
    episodes = [
        json.loads(line) for line in (meta / "episodes.jsonl").read_text().splitlines()
    ]
    tasks = [
        json.loads(line)["task"]
        for line in (meta / "tasks.jsonl").read_text().splitlines()
    ]
    if not episodes or tasks != list(instructions) or info["fps"] != FPS:
        raise ValueError("Missing episodes or inconsistent task labels / frequency")
    for key in ("observation.state", "action"):
        if info["features"][key]["names"] != list(joints):
            raise ValueError("Inconsistent arm joint ordering")
    offset = 0
    for index, episode in enumerate(episodes):
        table, video = files(root, index)
        df = pq.read_table(table)
        n = episode["length"]
        probe = json.loads(
            subprocess.check_output(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-select_streams",
                    "v:0",
                    "-count_frames",
                    "-show_entries",
                    "stream=width,height,nb_read_frames,r_frame_rate",
                    "-of",
                    "json",
                    video,
                ]
            )
        )["streams"][0]
        if (
            episode["episode_index"] != index
            or episode["tasks"] != [tasks[index % len(tasks)]]
            or n < 16
            or len(df) != n
            or int(probe["nb_read_frames"]) != n
            or (probe["width"], probe["height"], probe["r_frame_rate"])
            != (W, H, f"{FPS}/1")
        ):
            raise ValueError(f"Video/state mismatch in {index}")
        for k in ("observation.state", "action"):
            a = np.array(df[k].to_pylist())
            if a.shape != (n, len(joints)) or not np.isfinite(a).all():
                raise ValueError(f"Invalid {k} in episode {index}")
        if (
            not np.allclose(df["timestamp"].to_numpy(), np.arange(n) / FPS)
            or not np.array_equal(df["frame_index"].to_numpy(), np.arange(n))
            or not np.all(df["episode_index"].to_numpy() == index)
            or not np.all(df["task_index"].to_numpy() == index % len(tasks))
            or not np.all(df[LANGUAGE].to_numpy() == index % len(tasks))
            or not np.array_equal(df["index"].to_numpy(), np.arange(offset, offset + n))
        ):
            raise ValueError(f"Invalid alignment in {index}")
        offset += n
    if len(episodes) != info["total_episodes"] or offset != info["total_frames"]:
        raise ValueError("Incomplete dataset")
    print(
        f"Verified {len(episodes)} episodes, {offset} synchronized RGB/state/action samples"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pairs", type=int, default=4)
    args = parser.parse_args()
    if args.pairs < 1 or args.out.exists():
        parser.error("Choose a new destination and at least one pair")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent) as tmp:
        cam = Camera()
        try:
            episodes = []
            offset = 0
            for pair in range(args.pairs):
                distance = (
                    0.0 if pair == 0 else 0.3 + 0.65 * ((pair * 0.61803398875) % 1)
                )
                for _ in SIDES:
                    episode = collect(Path(tmp), cam, len(episodes), offset, distance)
                    episodes.append(episode)
                    offset += episode["length"]
                    print(episode, flush=True)
        finally:
            cam.close()
        metadata(Path(tmp), episodes)
        validate(Path(tmp))
        Path(tmp).rename(args.out)


if __name__ == "__main__":
    main()
