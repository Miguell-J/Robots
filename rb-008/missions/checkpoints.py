"""Read-only checks for single-GPU GR00T checkpoints on mounted storage."""

import argparse
import json
import re
from pathlib import Path


def checkpoints(root):
    """Match the numbered directories selected by the NVIDIA trainer."""
    return sorted(
        (
            p
            for p in root.glob("checkpoint-*")
            if p.is_dir() and re.fullmatch(r"checkpoint-[0-9]+", p.name)
        ),
        key=lambda p: int(p.name.split("-")[1]),
        reverse=True,
    )


def verify(path, *, resume=False):
    """Check index, shard headers and file lengths without loading model tensors."""
    state = json.loads((path / "trainer_state.json").read_text())
    step = state["global_step"]
    if path.name != f"checkpoint-{step}":
        raise ValueError("O passo registrado diverge do nome da pasta")
    for meta in ("config", "processor_config", "statistics", "embodiment_id"):
        if not json.loads((path / f"{meta}.json").read_text()):
            raise ValueError(f"Metadados vazios em {meta}")
    index = path / "model.safetensors.index.json"
    if index.is_file():
        entries = json.loads(index.read_text())
        mapping = entries["weight_map"]
        if not mapping:
            raise ValueError("Índice sem tensores")
        shards = set(mapping.values())
    else:
        mapping = None
        shards = {"model.safetensors"}
    total = 0
    for name in sorted(shards):
        if not re.fullmatch(r"model(?:-\d+-of-\d+)?\.safetensors", name):
            raise ValueError("Nome de arquivo de pesos inesperado")
        file = path / name
        with file.open("rb") as stream:
            size = int.from_bytes(stream.read(8), "little")
            if not 1 <= size <= 100_000_000:
                raise ValueError(f"Cabeçalho inválido em {name}")
            header = json.loads(stream.read(size).decode())
        header.pop("__metadata__", None)
        if mapping is not None and set(header) != {
            k for k, v in mapping.items() if v == name
        }:
            raise ValueError(f"Índice divergente em {name}")
        end = 0
        for start, stop in sorted(t["data_offsets"] for t in header.values()):
            if start != end or stop < start:
                raise ValueError(f"Intervalos inválidos em {name}")
            end = stop
        if not end or file.stat().st_size != end + 8 + size:
            raise ValueError(f"Arquivo incompleto em {name}")
        total += end
    if mapping is not None and entries["metadata"]["total_size"] != total:
        raise ValueError("Tamanho total divergente")
    if resume:
        for name in ("optimizer.pt", "scheduler.pt", "rng_state.pth"):
            if not (path / name).stat().st_size:
                raise ValueError(f"Estado vazio em {name}")
    return step


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    found = checkpoints(args.directory)
    if not found:
        parser.error("Nenhum checkpoint numerado encontrado")
    for path in found:
        status = "Pesos não verificados"
        try:
            verify(path)
            status = "Pesos disponíveis, sem retomada completa"
            verify(path, resume=True)
            status = "Pesos e arquivos de retomada presentes"
        except (OSError, ValueError, KeyError, TypeError) as exc:
            status += f" ({exc})"
        print(path.name, status)


if __name__ == "__main__":
    main()
