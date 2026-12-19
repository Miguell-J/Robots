"""Export the adjusted RB-008 physical model and its new meshes."""

import csv
import os
import xml.etree.ElementTree as ET
from collections import defaultdict
from copy import deepcopy
from pathlib import Path

import numpy as np

from model import (
    P,
    build,
    fmt,
    frames,
    move,
    park,
    parts,
    rev,
    rgb,
    root,
    stl,
    variant,
)

build()
out = Path(os.getenv("DEST", "."))
(out / "meshes").mkdir(exist_ok=True, parents=True)
(out / "checks").mkdir(exist_ok=True)

root = deepcopy(root)
root.set("name", rev)
for e in root.findall("material"):
    root.remove(e)
for i, mat in enumerate(P["colors"]):
    e = ET.Element("material", name=mat)
    ET.SubElement(e, "color", rgba=fmt(np.r_[(rgb(mat) / 255) ** 2.2, 1]))
    root.insert(i, e)
groups = defaultdict(list)
T = frames(park)
with open(out / "components.csv", "w") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["link", "component", "material", "faces", "lowest_mm"])
    for p in parts:
        n = p["link"]
        tri = p["V"][p["F"]]
        groups[n, p["mat"]].append(tri)
        w.writerow([n, p["name"], p["mat"], len(tri), move(T[n], p["V"])[:, 2].min()])
for link in root.findall("link"):
    for e in link.findall("visual"):
        link.remove(e)
    for (n, m), group in groups.items():
        if n != link.get("name"):
            continue
        path = f"meshes/{n}_{m}.stl"
        stl(out / path, np.vstack(group))
        with (out / path).open("r+b") as stream:
            stream.write(("Robbie " + rev.upper() + " mm").encode().ljust(80, b" "))
        e = ET.SubElement(link, "visual", name=f"{n}_{m}")
        ET.SubElement(e, "origin", xyz="0 0 0", rpy="0 0 0")
        ET.SubElement(
            ET.SubElement(e, "geometry"),
            "mesh",
            filename=path,
            scale="0.001 0.001 0.001",
        )
        ET.SubElement(e, "material", name=m)
ET.indent(root)
ET.ElementTree(root).write(
    out / (rev + ".urdf"), encoding="utf-8", xml_declaration=True
)
print(variant, len(parts), len(groups))
