"""Embed the current assembly into the offline RB-008 viewer."""

import base64
import json
import zlib
from pathlib import Path

import numpy as np

from model import (
    ORIGIN,
    P,
    X,
    Y,
    Z,
    build,
    frames,
    move,
    park,
    parts,
)

build()
reference = Path("src")
# One indexed mesh per component, in world coordinates for the parked pose.
T = frames(park)

verts = []
faces = []
records = []
count = 0
for p in parts:
    n = p["link"]
    v = move(T[n], p["V"])
    tri = p["F"]
    off = T[n][:3, :3] @ p["shift"]
    if n == "head":
        off = {"eye": X * 295, "crown": Z * 160, "visor": X * 160}.get(
            p["name"].split("_")[0], ORIGIN
        )
    shift = ORIGIN
    if n.startswith("leg_"):
        j = ["coxa", "femur", "tibia", "foot"].index(n.split("_")[-1])
        shift = T[n][:3, 0] * (80 + j * 61) + Z * (110 - j * 32)
    elif n in ["head", "neck_yaw", "torso"]:
        shift = Z * {"torso": 221, "neck_yaw": 369, "head": 486}[n]
    elif n.startswith(("left", "right")):
        shift = Z * 221 + Y * (1 if n.startswith("left") else -1) * 302
    records.append(
        [
            len(tri),
            p["mat"],
            n,
            p["kind"],
            p["name"],
            off.round(4).tolist(),
            n == "leg_L1_femur",
            shift.round(4).tolist(),
        ]
    )
    verts.append(v)
    faces.append(tri + count)
    count += len(v)
pos = np.vstack(verts).astype("<f4")
idx = np.vstack(faces).astype("<u4")
raw = pos.tobytes() + idx.tobytes()
data = [
    P["colors"],
    records,
    len(pos),
    base64.b64encode(zlib.compress(raw, 8)).decode(),
]
path = np.linspace(0, P["raised_elbow_rad"], 89).tolist()
elbow = T["left_forearm"][:3, 3]
Path("viewer.html").write_text(
    (reference / "template.html")
    .read_text()
    .replace(
        "/*APP*/",
        (reference / "viewer.js")
        .read_text()
        .replace("PIVOT_HERE", ", ".join(f"{v:.6f}" for v in elbow))
        .replace("PATH_HERE", json.dumps(path))
        .replace("DATA_HERE", json.dumps(data, separators=(",", ":"))),
    )
)
