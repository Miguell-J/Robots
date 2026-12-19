"""Reconstruct poses independently from the emitted URDF (mm, radians)."""

import csv
import json
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from inspection import frame, sat, vec
from scipy.spatial.transform import Rotation

root = ET.parse("rb-008.urdf").getroot()
joints = root.findall("joint")
parent = {j.find("child").get("link"): j.find("parent").get("link") for j in joints}
boxes = [
    (link.get("name"), frame(b), vec(b.find("geometry/box").get("size")) * 500)
    for link in root.findall("link")
    for b in link.findall("collision")
]
for n, t, h in boxes:
    t[:3, 3] *= 1000


def fk(q):
    T = {"pelvis": np.eye(4)}
    T["pelvis"][2, 3] = 730
    for j in joints:
        n = j.find("child").get("link")
        t = frame(j)
        t[:3, 3] *= 1000
        angle = q.get(j.get("name"), 0.0)
        lim = j.find("limit")
        assert (
            float(lim.get("lower", "-inf")) <= angle <= float(lim.get("upper", "inf"))
        )
        t[:3, :3] = (
            t[:3, :3]
            @ Rotation.from_rotvec(vec(j.find("axis").get("xyz")) * angle).as_matrix()
        )
        T[n] = T[parent[n]] @ t
    return T


def pose(angle, turn=0.0):
    return dict(left_forearm_joint=angle, right_forearm_joint=angle, torso_joint=turn)


def overlaps(T):
    items = []
    for n, t, h in boxes:
        m = T[n] @ t
        items.append((m[:3, 3], m[:3, :3], h))
    x = np.array([p for p, R, h in items])
    half = np.array([abs(R) @ h for p, R, h in items])
    mask = np.all(abs(x[:, None] - x) <= half[:, None] + half, axis=-1)
    for i, j in zip(*np.where(np.tril(mask, -1))):
        a, b = boxes[i][0], boxes[j][0]

        def prev(n):
            return "torso" if n.endswith("_upper_arm") else parent.get(n)

        if a == b or a == prev(b) or b == prev(a):
            continue
        gap = sat(items[i], items[j])
        if gap > 1e-4:
            yield [a, b, round(float(gap), 4)]


angle = json.loads(Path("parameters.json").read_text())["raised_elbow_rad"]
path = np.linspace(0, angle, 89)
poses = {
    "neutral": pose(0),
    "raised": pose(angle),
    "raised90": pose(angle, np.pi / 2),
    "low90": pose(0, np.pi / 2),
}
poses.update({str(i): pose(a) for i, a in enumerate(path[1:-1], 1)})

if __name__ == "__main__":
    scenes = {}
    with open("checks/box_contacts.csv", "w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["pose", "a", "b", "overlap_mm"])
        for name, q in poses.items():
            T = fk(q)
            scenes[name] = {n: t.flatten().tolist() for n, t in T.items()}
            for row in overlaps(T):
                w.writerow([name] + row)
    Path("checks/poses.json").write_text(json.dumps(scenes, separators=(",", ":")))
