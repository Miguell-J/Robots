"""One-GPU training for the RB-008 reach task. Run from the Colab notebook."""

import fcntl
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from .checkpoints import checkpoints, verify

GOAL = 1000
PAIRS = 25
REVISION = "83485ee431d67abd90f3d7032e917df368bef05f"
ROOT = Path("/content/drive/MyDrive/Robbie/rb-008")
WORK = Path("/content/robbie-groot")
DEST = "rb008-groot-auto"
LEGACY = "rb008-groot-v1"
GB = 10**9
INVALID = (ValueError, KeyError, TypeError, AttributeError, OSError)


def report(path, **data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


def valid_step(path):
    step = verify(path)
    config = json.loads((path / "config.json").read_text())
    ids = json.loads((path / "embodiment_id.json").read_text())
    if config.get("model_type") != "Gr00tN1d7" or "new_embodiment" not in ids:
        raise ValueError("Modelo incompatível com o RB-008")
    if type(step) is not int or step <= 0:
        raise ValueError("Passo inválido")
    return step


def select(root, work):
    """Keep the trainer's relative step separate from cumulative updates."""
    best = (0, None)
    candidates = [(p, 0) for p in checkpoints(root / LEGACY)]
    for folder in [root / DEST, work]:
        for run in folder.glob("run-*"):
            try:
                info = json.loads((run / "start.json").read_text())
                offset = info["offset"]
                if (
                    info["pairs"] != PAIRS
                    or info["revision"] != REVISION
                    or type(offset) is not int
                    or not 0 <= offset < GOAL
                ):
                    continue
                candidates.extend(
                    (p, offset)
                    for p in checkpoints(run / "training" if folder == work else run)
                )
            except INVALID:
                continue
    for path, offset in candidates:
        try:
            total = offset + valid_step(path)
            if total > GOAL:
                raise ValueError("Checkpoint acima da meta")
            if total > best[0]:
                best = (total, path)
        except INVALID as error:
            print(f"Ignorado {path.name} — {error}")
    if candidates and not best[1]:
        raise RuntimeError(
            "Nenhum checkpoint válido. Confira o Drive antes de reiniciar."
        )
    return best


def publish(checkpoint, destination):
    """Publish only a verified copy. Never replace an earlier run."""
    step = valid_step(checkpoint)
    destination.mkdir(parents=True, exist_ok=True)
    final = destination / checkpoint.name
    if final.exists():
        if valid_step(final) != step:
            raise ValueError("Destino inconsistente")
        return final
    with TemporaryDirectory(dir=destination, prefix=".upload-") as staging:
        pending = Path(staging) / checkpoint.name
        shutil.copytree(checkpoint, pending, copy_function=shutil.copyfile)
        if valid_step(pending) != step:
            raise ValueError("Falha na verificação da cópia")
        report(
            destination / "start.json",
            **json.loads((checkpoint.parent.parent / "start.json").read_text()),
        )
        pending.rename(final)
    valid_step(final)
    return final


def schedule(offset, free, goal=GOAL):
    remaining = goal - offset
    if free < 14 * GB:
        raise RuntimeError(
            "Reserve pelo menos 14 GB livres no Drive para os pesos finais."
        )
    # At most one intermediate copy plus the final checkpoint.
    interval = (remaining + 1) // 2 if free >= 28 * GB else remaining
    return remaining, interval


def setup(work):
    repo = work / "Isaac-GR00T"
    current = Path("/content/Isaac-GR00T")
    if current.is_dir() and (current / ".git").exists():
        head = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=current, text=True
        )
        if head.strip() == REVISION:
            repo = current
    if not (repo / ".git").exists():
        subprocess.run(["git", "init", "-q", repo], check=True)
    if subprocess.run(
        ["git", "rev-parse", "--quiet", "--verify", "HEAD"],
        cwd=repo,
        stdout=subprocess.DEVNULL,
    ).returncode:
        subprocess.run(
            [
                "git",
                "fetch",
                "-q",
                "--depth=1",
                "https://github.com/NVIDIA/Isaac-GR00T.git",
                REVISION,
            ],
            cwd=repo,
            check=True,
        )
        subprocess.run(["git", "checkout", "--detach", REVISION], cwd=repo, check=True)
    if (
        subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repo, text=True
        ).strip()
        != REVISION
    ):
        raise RuntimeError("Versão incompatível de Isaac-GR00T")
    if not shutil.which("ffprobe") or not shutil.which("ffmpeg"):
        subprocess.run(["apt-get", "update", "-qq"], check=True)
        subprocess.run(["apt-get", "install", "-y", "ffmpeg"], check=True)
    if not shutil.which("uv"):
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "uv"], check=True)
    subprocess.run(
        ["uv", "sync", "--frozen", "--python", "3.12", "--quiet"], cwd=repo, check=True
    )
    gp = repo / ".venv/bin/python"
    subprocess.run(
        ["uv", "pip", "install", "--quiet", "--python", gp, "mujoco==3.3.0"], check=True
    )
    return repo, gp


def train(command, env, run, destination, offset, interval, goal=GOAL):
    """Mirror the midpoint while training continues on local storage."""
    middle = run / f"checkpoint-{interval}"
    final = run / f"checkpoint-{goal - offset}"
    synced = middle == final
    with subprocess.Popen(command, env=env, start_new_session=True) as process:
        try:
            while process.poll() is None:
                if not synced and (middle / "processor_config.json").exists():
                    try:
                        valid_step(middle)
                    except INVALID:
                        pass  # The trainer is still writing.
                    else:
                        synced = True
                        try:
                            publish(middle, destination)
                            print(f"Drive atualizado no passo {offset + interval}.")
                        except INVALID as error:
                            print(f"Falha na cópia intermediária. {error}")
                time.sleep(3)
        except BaseException:
            if process.poll() is None:
                import signal

                os.killpg(process.pid, signal.SIGTERM)
            raise
    if process.returncode:
        raise RuntimeError(
            f"Treino interrompido com código {process.returncode}. Consulte a saída acima."
        )
    valid_step(final)
    for attempt in range(3):
        try:
            return publish(final, destination)
        except OSError:
            if attempt == 2:
                print(f"Preserve esta sessão. Pesos locais em {final}")
                raise
            time.sleep(10)


def evaluate(gp, repo, checkpoint, folder, env):
    folder.mkdir(parents=True, exist_ok=True)
    results = {}
    for side in ("left", "right"):
        video = folder / f"{side}.mp4"
        attempt = subprocess.run(
            [
                gp,
                "-m",
                "missions.run",
                "--targets",
                side,
                "--checkpoint",
                checkpoint,
                "--video",
                video,
            ],
            env={**env, "PYTHONPATH": str(repo)},
        )
        results[side] = {
            "success": attempt.returncode == 0,
            "video": video.is_file() and video.stat().st_size > 0,
        }
    report(folder / "results.json", **results)
    print(
        f"Avaliação de contato em simulação — {sum(r['success'] for r in results.values())}/2. {folder}"
    )
    if not all(r["video"] for r in results.values()):
        raise RuntimeError(
            "Pesos salvos. Avaliação incompleta. Execute novamente para repetir só os testes."
        )
    return results


def run_all(root, work, token):
    output = root / DEST
    output.mkdir(exist_ok=True, parents=True)
    offset, source = select(root, work)
    print(f"Passos aproveitados — {offset}/{GOAL}. Origem — {source}")
    if source and source.is_relative_to(work):
        source = publish(source, output / ("run-" + uuid4().hex[:12]))
    if offset == GOAL:
        print(f"Modelo completo em {source}. Nenhum passo adicional.")
        report(
            output / "modelo.json", steps=GOAL, checkpoint=str(source.relative_to(root))
        )
        result_root = source.parent if source.is_relative_to(output) else output
        for result in result_root.glob("eval-*/results.json"):
            try:
                videos = json.loads(result.read_text())
                if all(
                    videos[side]["video"] and (result.parent / f"{side}.mp4").is_file()
                    for side in ("left", "right")
                ):
                    print(f"Vídeos e resultados em {result.parent}")
                    return
            except INVALID:
                continue
    else:
        steps, interval = schedule(offset, shutil.disk_usage(output).free)
        print(
            f"{steps} atualizações com novo otimizador. Salvar a cada {interval} passos."
        )
    print("Preparando o ambiente isolado do Isaac-GR00T.")
    repo, gp = setup(work)
    env = {
        **os.environ,
        "HF_TOKEN": token,
        "WANDB_MODE": "disabled",
        "HF_HUB_DISABLE_PROGRESS_BARS": "1",
    }
    if offset < GOAL:
        # Two numbered checkpoints and the trainer's final export, plus downloads.
        free = shutil.disk_usage(work).free / GB
        print(f"Disco local após a instalação — {free:.1f} GB livres.")
        if free < (46 if source else 59) - (12 if steps == interval else 0):
            raise RuntimeError(
                "Disco local insuficiente para os checkpoints e o modelo final."
            )
        data = work / f"pairs-{PAIRS}"
        if not data.exists():
            print("Gerando as demonstrações de alcance.")
            subprocess.run(
                [gp, "-m", "missions.dataset", "--pairs", str(PAIRS), "--out", data],
                check=True,
            )
        name = "run-" + uuid4().hex[:12]
        local = work / name
        destination = output / name
        # missions.train refuses existing output folders. Use the child directory.
        local.mkdir()
        report(
            local / "start.json",
            offset=offset,
            pairs=PAIRS,
            revision=REVISION,
            source=str(source) if source else None,
        )
        job = local / "training"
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
            "--steps",
            str(steps),
            "--save-every",
            str(interval),
            "--weights-only",
        ]
        if source:
            command.extend(["--from-weights", source])
        source = train(command, env, job, destination, offset, interval)
    report(output / "modelo.json", steps=GOAL, checkpoint=str(source.relative_to(root)))
    print(f"Modelo salvo e verificado em {source}")
    eval_root = source.parent if source.is_relative_to(output) else output
    evaluate(gp, repo, source, eval_root / f"eval-{uuid4().hex[:8]}", env)


def main():
    token = os.environ.pop("HF_TOKEN")
    WORK.mkdir(parents=True, exist_ok=True)
    os.environ.update(
        MUJOCO_GL="egl",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        PYTHONUNBUFFERED="1",
    )
    with (WORK / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(
                "Já existe um treino deste notebook nesta máquina."
            ) from error
        run_all(ROOT, WORK, token)


if __name__ == "__main__":
    main()
