"""Independent rigid transforms, box overlap, inertia and STL reader."""

import struct
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def vec(s):
    return np.array(list(map(float, s.split())))


def frame(e):
    T = np.eye(4)
    T[:3, 3] = vec(e.find("origin").get("xyz"))
    T[:3, :3] = Rotation.from_euler("xyz", vec(e.find("origin").get("rpy"))).as_matrix()
    return T


def sat(a, b):
    # Eixos locais nas colunas. Ignorar produtos quase nulos.
    p, R, h = a
    q, S, k = b
    axes = np.vstack((R.T, S.T, np.cross(R.T[:, None], S.T).reshape(-1, 3)))
    norms = np.linalg.norm(axes, axis=1)
    axes = axes[norms > 1e-9] / norms[norms > 1e-9, None]
    return np.min(np.abs(axes @ R) @ h + np.abs(axes @ S) @ k - np.abs(axes @ (p - q)))


def props(e):
    a = e.find("inertia").attrib
    inertia_matrix = np.array(
        [[float(a["i" + "".join(sorted([u, v]))]) for u in "xyz"] for v in "xyz"]
    )
    F = frame(e)
    return (
        float(e.find("mass").get("value")),
        F[:3, 3],
        F[:3, :3] @ inertia_matrix @ F[:3, :3].T,
    )


def valid(inertia_matrix):
    d = np.linalg.eigvalsh(inertia_matrix)
    return d[0] > 0 and d[2] <= sum(d[:2]) + 1e-12


def read_stl(path):
    data = Path(path).read_bytes()
    n = struct.unpack_from("<I", data, 80)[0]
    if len(data) != 84 + 50 * n:
        raise ValueError(f"STL binário inválido: {path}")
    dtype = np.dtype(
        [("normal", "<f4", 3), ("vertices", "<f4", (3, 3)), ("attribute", "<u2")]
    )
    return np.frombuffer(data, dtype=dtype, offset=84, count=n)["vertices"].astype(
        float
    )
