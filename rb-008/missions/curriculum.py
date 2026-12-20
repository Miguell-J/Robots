"""Build the v2 dataset, warm-start from v1 and benchmark the resulting candidate."""

import fcntl
import json
import os
import shutil
import subprocess
from uuid import uuid4

from .checkpoints import checkpoints
from .colab import (
    DEST,
    GB,
    GOAL,
    INVALID,
    REVISION,
    ROOT,
    WORK,
    publish,
    report,
    schedule,
    setup,
    train,
    valid_step,
)

VERSION = "rb-008-groot-v2"
TARGET = 5000


def dimensions(path):
    data = json.loads((path / "statistics.json").read_text())["new_embodiment"]
    sizes = [len(data[key]["arms"]["mean"]) for key in ("state", "action")]
    if sizes[0] != sizes[1]:
        raise ValueError("State and action widths differ")
    return sizes[0]


def baseline(root):
    metadata = json.loads((root / DEST / "modelo.json").read_text())
    path = (root / metadata["checkpoint"]).resolve()
    if not path.is_relative_to(root.resolve()) or metadata["steps"] != GOAL:
        raise ValueError("Expected local GR00T v1 manifest at 1000 steps")
    offset = json.loads((path.parent / "start.json").read_text())["offset"]
    if offset + valid_step(path) != GOAL or dimensions(path) != 14:
        raise ValueError("Invalid GR00T v1 weights")
    return path


def select(root, work):
    best = (GOAL, None)
    for folder in (root / VERSION, work):
        for run in folder.glob("run-*"):
            try:
                info = json.loads((run / "start.json").read_text())
                offset = info["offset"]
                if (
                    info["version"] != VERSION
                    or info["revision"] != REVISION
                    or not 0.62 <= info["grip"] <= 0.85
                    or type(offset) is not int
                    or not GOAL <= offset < TARGET
                ):
                    continue
            except INVALID:
                continue
            for path in checkpoints(run / "training" if folder == work else run):
                try:
                    total = offset + valid_step(path)
                    if best[0] < total <= TARGET and dimensions(path) == 42:
                        best = (total, path)
                except INVALID as error:
                    print(f"Checkpoint incompleto — {path.name} — {error}")
    return best if best[1] else (GOAL, baseline(root))


def run_all(root, work, token):
    dest = root / VERSION
    dest.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    offset, source = select(root, work)
    if source.is_relative_to(work):
        source = publish(source, dest / ("run-" + uuid4().hex[:12]))
    print(f"{VERSION} · {offset}/{TARGET} passos. Pesos em {source}")
    index = dest / "modelo.json"
    if offset == TARGET:
        for results in source.parent.glob("eval-*/results.json"):
            if complete(results):
                save_result(root, index, source, results)
                return
    else:
        steps, interval = schedule(offset, shutil.disk_usage(dest).free, TARGET)
        print(
            f"Novo otimizador. Mais {steps} passos. Intervalo de gravação de {interval}."
        )
    repo, gp = setup(work.parent)
    env = {
        **os.environ,
        "HF_TOKEN": token,
        "WANDB_MODE": "disabled",
        "HF_HUB_DISABLE_PROGRESS_BARS": "1",
        "PYTHONPATH": str(repo),
    }
    if offset > GOAL:
        grip = json.loads((source.parent / "start.json").read_text())["grip"]
    else:
        tuning = dest / "grip.json"
        if not tuning.is_file():
            subprocess.run([gp, "-m", "missions.grip", "--out", tuning], check=True)
        grip = json.loads(tuning.read_text())["gain"]
        if not 0.62 <= grip <= 0.85:
            raise ValueError("Invalid grip amplitude")
    if offset < TARGET:
        if shutil.disk_usage(work).free < (46 if interval < steps else 34) * GB:
            raise RuntimeError(
                "Espaço insuficiente no disco do Colab. Use uma sessão nova."
            )
        data = work / f"demonstrations-42-{grip:.10f}"
        if not data.exists():
            subprocess.run(
                [gp, "-m", "missions.practice", "--out", data, "--grip", str(grip)],
                check=True,
            )
        name = "run-" + uuid4().hex[:12]
        run = work / name
        run.mkdir()
        report(
            run / "start.json",
            version=VERSION,
            offset=offset,
            revision=REVISION,
            grip=grip,
            source=str(source.relative_to(root)),
            channels=42,
        )
        destination = dest / name
        destination.mkdir()
        shutil.copyfile(data / "meta/scenarios.json", destination / "scenarios.json")
        job = run / "training"
        command = [
            gp,
            "-m",
            "missions.train",
            "--repo",
            repo,
            "--data",
            data,
            "--out",
            job,
            "--from-weights",
            source,
            "--steps",
            str(steps),
            "--save-every",
            str(interval),
            "--hands",
            "--weights-only",
        ]
        source = train(command, env, job, destination, offset, interval, TARGET)
        if dimensions(source) != 42:
            raise ValueError("O processador salvo não tem 42 canais.")
    print(f"Pesos verificados em {source}. Iniciando a avaliação.")
    report(
        index, steps=TARGET, checkpoint=str(source.relative_to(root)), qualified=None
    )
    folder = source.parent / ("eval-" + uuid4().hex[:8])
    subprocess.run(
        [
            gp,
            "-m",
            "missions.benchmark",
            "--checkpoint",
            source,
            "--grip",
            str(grip),
            "--out",
            folder,
        ],
        env=env,
        check=True,
    )
    results = folder / "results.json"
    if not complete(results):
        raise RuntimeError("Avaliação incompleta. Os pesos foram preservados.")
    save_result(root, index, source, results)


def complete(path):
    try:
        metrics = json.loads(path.read_text())
        return (
            metrics["controller"] == "GR00T"
            and metrics["total"] == 24
            and type(metrics["qualified"]) is bool
            and (path.parent / "trials.json").is_file()
        )
    except INVALID:
        return False


def save_result(root, index, source, results):
    stats = json.loads(results.read_text())
    report(
        index,
        steps=TARGET,
        checkpoint=str(source.relative_to(root)),
        evaluation=str(results.relative_to(root)),
        qualified=stats["qualified"],
    )
    print(f"Resultado — {stats['passed']}/{stats['total']} sequências. {results}")
    print(
        "Critério atingido."
        if stats["qualified"]
        else "Candidato abaixo do critério. Conserve a v1 como referência."
    )


def main():
    token = os.environ.pop("HF_TOKEN")
    os.environ.update(
        MUJOCO_GL="egl",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        PYTHONUNBUFFERED="1",
    )
    WORK.mkdir(exist_ok=True, parents=True)
    with (WORK / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run_all(ROOT, WORK / VERSION, token)


if __name__ == "__main__":
    main()
