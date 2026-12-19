"""Screen installed RB-008 STL surfaces at the sampled joint positions."""

import csv
import itertools
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

from vtkmodules.vtkCommonMath import vtkMatrix4x4
from vtkmodules.vtkCommonTransforms import vtkTransform
from vtkmodules.vtkFiltersCore import vtkAppendPolyData
from vtkmodules.vtkFiltersModeling import vtkCollisionDetectionFilter
from vtkmodules.vtkIOGeometry import vtkSTLReader

d = Path(sys.argv[1])
root = ET.parse(d / "rb-008.urdf").getroot()
parent = {
    j.find("child").get("link"): j.find("parent").get("link")
    for j in root.findall("joint")
}
for s in ["left", "right"]:
    parent[s + "_upper_arm"] = "torso"
parts = {}
for link in root.findall("link"):
    if link.find("visual") is None:
        continue
    merge = vtkAppendPolyData()
    for e in link.findall("visual"):
        r = vtkSTLReader()
        r.SetFileName(str(d / e.find("geometry/mesh").get("filename")))
        r.MergingOff()
        r.Update()
        merge.AddInputData(r.GetOutput())
    merge.Update()
    parts[link.get("name")] = merge.GetOutput()
scenes = json.loads((d / "checks/poses.json").read_text())
bounds = {}
for name, scene in scenes.items():
    bounds[name] = {}
    for n, part in parts.items():
        mat = vtkMatrix4x4()
        mat.DeepCopy(scene[n])
        bb = part.GetBounds()
        corners = [
            mat.MultiplyPoint([*p, 1])
            for p in itertools.product(bb[:2], bb[2:4], bb[4:])
        ]
        bounds[name][n] = [(min(v), max(v)) for v in zip(*corners)]
with open(d / "checks/contacts.csv", "w") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["pose", "a", "b", "adjacent", "xyz_mm"])
    for a, b in itertools.combinations(parts, 2):
        adjacent = parent.get(a) == b or parent.get(b) == a
        filt = None
        for name, scene in scenes.items():
            if name.isdigit() and (
                adjacent or not any(n.startswith(("left_", "right_")) for n in (a, b))
            ):
                continue
            if any(
                x[1] < y[0] or y[1] < x[0]
                for x, y in zip(bounds[name][a], bounds[name][b])
            ):
                continue
            if filt is None:
                filt = vtkCollisionDetectionFilter()
                ts = [vtkTransform(), vtkTransform()]
                for i, n in enumerate([a, b]):
                    filt.SetInputData(i, parts[n])
                    filt.SetTransform(i, ts[i])
                filt.SetCollisionModeToFirstContact()
                filt.SetNumberOfCellsPerNode(8)
            for i, n in enumerate([a, b]):
                ts[i].SetMatrix(scene[n])
            filt.Modified()
            filt.Update()
            if filt.GetNumberOfContacts():
                w.writerow(
                    [
                        name,
                        a,
                        b,
                        adjacent,
                        " ".join(
                            "%.3f" % v for v in filt.GetContactsOutput().GetPoint(0)
                        ),
                    ]
                )
    f.flush()
