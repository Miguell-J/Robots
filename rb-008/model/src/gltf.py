"""glTF 2.0, Y up, metres. Each link has a pivot in its URDF reference frame."""

import json
import struct
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from model import (
    P,
    X,
    Y,
    build,
    corner_normals,
    frame,
    move,
    park,
    parts,
    rev,
    rgb,
)

build()
doc = dict(
    asset=dict(version="2.0", generator="Robbie " + rev.upper()),
    scene=0,
    scenes=[dict(nodes=[0])],
    nodes=[
        dict(
            name="Robbie",
            rotation=Rotation.from_rotvec(-np.pi / 2 * X).as_quat().tolist(),
            children=[1],
        )
    ],
    materials=[],
    bufferViews=[],
    accessors=[],
    meshes=[],
)
data = bytearray()


def accessor(arr):
    a = arr.astype("<f4").reshape(-1, 3)
    idx = len(doc["bufferViews"])
    doc["bufferViews"].append(
        dict(buffer=0, byteOffset=len(data), byteLength=a.nbytes, target=34962)
    )
    data.extend(a.tobytes())
    doc["accessors"].append(
        dict(
            bufferView=idx,
            componentType=5126,
            count=len(a),
            type="VEC3",
            min=a.min(0).tolist(),
            max=a.max(0).tolist(),
        )
    )
    return idx


for m in P["colors"]:
    metal, rough = {
        "wine": (0.31, 0.26),
        "garnet": (0.24, 0.40),
        "slate": (0.36, 0.43),
        "brass": (0.72, 0.29),
        "black": (0.17, 0.49),
        "glass": (0.46, 0.13),
        "white": (0.09, 0.38),
        "light": (0, 0.18),
        "alloy": (0.7, 0.31),
    }.get(m, (0.34, 0.32))
    doc["materials"].append(
        dict(
            name=m,
            alphaMode="OPAQUE",
            pbrMetallicRoughness=dict(
                baseColorFactor=np.r_[(rgb(m) / 255) ** 2.2, 1].tolist(),
                metallicFactor=metal,
                roughnessFactor=rough,
            ),
            emissiveFactor=([1, 1, 1] if m == "light" else [0, 0, 0]),
        )
    )
root = ET.parse(rev + ".urdf").getroot()
idmap = {}
for link in root.findall("link"):
    n = link.get("name")
    idmap[n] = len(doc["nodes"])
    node = dict(name=n)
    if n == "pelvis":
        node["translation"] = [0, 0, 0.73]
    doc["nodes"].append(node)
    bymat = defaultdict(list)
    for p in parts:
        if p["link"] == n:
            bymat[p["mat"]].append(p)
    primitives = []
    for mat, group in bymat.items():
        pos = accessor(np.vstack([p["V"][p["F"]] for p in group]) * 0.001)
        norm = accessor(np.vstack([corner_normals(p, p["V"]) for p in group]))
        primitives.append(
            dict(
                material=list(P["colors"]).index(mat),
                attributes=dict(POSITION=pos, NORMAL=norm),
            )
        )
    if primitives:
        node["mesh"] = len(doc["meshes"])
        doc["meshes"].append(dict(name=n, primitives=primitives))
for j in root.findall("joint"):
    a = idmap[j.find("parent").get("link")]
    b = idmap[j.find("child").get("link")]
    doc["nodes"][a].setdefault("children", []).append(b)
    t = frame(j)
    R = Rotation.from_matrix(t[:3, :3]) * Rotation.from_rotvec(
        park.get(j.get("name"), 0) * Y
    )
    doc["nodes"][b].update(translation=t[:3, 3].tolist(), rotation=R.as_quat().tolist())
doc["buffers"] = [dict(byteLength=len(data))]
meta = json.dumps(doc, separators=(",", ":"), allow_nan=False).encode()
meta += b" " * (-len(meta) % 4)
file = Path("rb-008.glb")
file.write_bytes(
    struct.pack("<4sIII4s", b"glTF", 2, len(meta) + len(data) + 28, len(meta), b"JSON")
    + meta
    + struct.pack("<I4s", len(data), b"BIN\0")
    + data
)
raw = file.read_bytes()
_, version, size, offset, _ = struct.unpack_from("<4sIII4s", raw)
obj = json.loads(raw[20 : 20 + offset])
assert size == len(raw) and version == 2
points = []


def check(i, T):
    n = obj["nodes"][i]
    m = np.eye(4)
    m[:3, :3] = Rotation.from_quat(n.get("rotation", [0, 0, 0, 1])).as_matrix()
    m[:3, 3] = n.get("translation", [0, 0, 0])
    t = T @ m
    if "mesh" in n:
        for p in obj["meshes"][n["mesh"]]["primitives"]:
            for tag, accessor in p["attributes"].items():
                view = obj["bufferViews"][obj["accessors"][accessor]["bufferView"]]
                x = np.frombuffer(
                    raw,
                    "<f4",
                    count=view["byteLength"] // 4,
                    offset=28 + offset + view["byteOffset"],
                ).reshape(-1, 3)
                if tag == "POSITION":
                    points.append(move(t, x))
                else:
                    assert np.max(abs(np.linalg.norm(x, axis=1) - 1)) < 1e-5
    for child in n.get("children", []):
        check(child, t)


check(0, np.eye(4))
v = np.vstack(points)
print(
    len(doc["meshes"]),
    "meshes",
    len(v) // 3,
    "triangles",
    len(doc["materials"]),
    "materials",
)
print("bounds glTF Y up", v.min(0), v.max(0))
