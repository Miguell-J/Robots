"""Measure the STL files referenced by the URDF, independent of model.py."""

import csv
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from inspection import frame, read_stl, vec
from motion import fk, poses


def section(tri, end, t=0.43):
    # Intersections with a plane normal to the pivot-to-pivot line.
    a = end / np.linalg.norm(end)
    u = np.cross([0, 1, 0], a)
    u /= np.linalg.norm(u)
    v = np.cross(a, u)
    d = tri @ a - t * np.linalg.norm(end)
    i, j = np.where((d <= 0) & (np.roll(d, -1, axis=1) > 0))
    k = (j + 1) % 3
    p = tri[i, j] + (tri[i, k] - tri[i, j]) * (d[i, j] / (d[i, j] - d[i, k]))[:, None]
    return np.ptp(p @ np.array([u, v]).T, axis=0).round(2).tolist()


baseline = ET.parse("src/reference.urdf").getroot()
revised = ET.parse("rb-008.urdf").getroot()


# Compare unchanged geometry and dynamics independently. Arm joints intentionally moved.
def reduced(root):
    for tag in ("link", "joint"):
        for item in root.findall(tag):
            if item.get("name").startswith(("left_", "right_")):
                root.remove(item)
    for material in root.findall("material"):
        root.remove(material)
    for vis in root.findall("link"):
        for item in vis.findall("visual"):
            vis.remove(item)
    root.attrib.pop("name", None)
    return ET.canonicalize(ET.tostring(root), strip_text=True)


def lengths(root):
    return [
        np.linalg.norm(
            vec(root.find(f"joint[@name='right_{seg}_joint']/origin").get("xyz"))
        )
        * 1000
        for seg in ["forearm", "forearm_roll"]
    ]


before, after = lengths(baseline), lengths(revised)
assert len(revised.findall("joint")) == 69
assert len(revised.findall("link/visual/geometry/mesh")) > 0
assert reduced(baseline) == reduced(revised)
T = fk(poses["neutral"])
raised = fk(poses["raised"])


def measure(folder, variant):
    file = folder / "rb-008.urdf"
    local = {}
    root = ET.parse(file).getroot()
    dims = {}
    pts = {}
    proxies = []
    faces = 0
    for link in root.findall("link"):
        n = link.get("name")
        v = link.findall("visual")
        if not v:
            continue
        mats = []
        for e in v:
            m = e.find("geometry/mesh")
            a = read_stl(str(folder / m.get("filename"))).astype(float)
            assert np.isfinite(a).all()
            assert (
                np.linalg.norm(
                    np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0]), axis=1
                ).min()
                > 1e-10
            )
            assert (
                e.find("origin").get("xyz") == "0 0 0"
                and e.find("origin").get("rpy") == "0 0 0"
            )
            mats.append(a * vec(m.get("scale")) * 1000)
            faces += len(a)
        tri = np.vstack(mats)
        loc = np.unique(tri.reshape(-1, 3), axis=0)
        local[n] = loc
        pts[n] = loc @ T[n][:3, :3].T + T[n][:3, 3]
        if n in ["right_upper_arm", "right_forearm", "leg_R1_tibia", "leg_R1_femur"]:
            j = next(
                j for j in root.findall("joint") if j.find("parent").get("link") == n
            )
            dims[n] = section(tri, vec(j.find("origin").get("xyz")) * 1000)
        if n == "leg_R1_foot":
            dims["foot"] = np.ptp(loc, axis=0)[:2].round(2).tolist()
        for c in link.findall("collision"):
            tr = frame(c)
            tr[:3, 3] *= 1000
            proxies.append((T[n] @ tr, vec(c.find("geometry/box").get("size")) * 500))
    cloud = np.vstack(list(pts.values()))
    low = min(
        v[:, 2].min() for n, v in pts.items() if n.startswith(("left_", "right_"))
    )
    high = max(
        v[:, 2].max() for n, v in pts.items() if n.startswith("leg_") or n == "pelvis"
    )
    floor = [float(v[:, 2].min()) for n, v in pts.items() if n.endswith("_foot")]
    assert (
        len(floor) == 6 and max(map(abs, floor)) < 0.001 and cloud[:, 2].min() > -0.001
    )
    report = dict(
        section_mm=dims,
        non_arm_physics_equal=True,
        arm_segments_old_mm=before,
        arm_segments_mm=after,
        arm_change_pct=100 * (sum(after) / sum(before) - 1),
        raised_vertical_bound_mm=round(
            float(
                min(
                    (v @ raised[n][2, :3] + raised[n][2, 3]).min()
                    for n, v in local.items()
                    if n.startswith(("left_", "right_"))
                )
                - high
            ),
            3,
        ),
        boxes=len(proxies),
        triangles=faces,
        foot_min_z_mm=floor,
        vertical_bound_mm=round(float(low - high), 3),
        size_mm=np.ptp(cloud, axis=0).round(3).tolist(),
    )
    if variant in ("RB-008",):
        # Distance from vertices to union of all oriented boxes in parked pose.
        rows = []
        for n, v in pts.items():
            dist = np.full(len(v), np.inf)
            for t, h in proxies:
                d = np.maximum(np.abs((v - t[:3, 3]) @ t[:3, :3]) - h, 0.0)
                dist = np.minimum(dist, (d * d).sum(1))
            rows.append(
                [n, round(float(np.sqrt(dist.max())), 4), int((dist > 4).sum())]
            )
        with open("checks/coverage_" + variant + ".csv", "w") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["link", "max_mm", "over_2mm"])
            w.writerows(sorted(rows, key=lambda a: -a[1]))
        report["max_outside_mm"] = max(r[1] for r in rows)
    print(variant, dims, report.get("max_outside_mm"), flush=True)
    assert report["raised_vertical_bound_mm"] > 0
    assert len(pts) == 66 and report["boxes"] == 112
    # Disjoint projection intervals give a lower bound on solid separation.
    # Use coordinate axes and diagonal planes in the floor plane.
    a = np.linspace(0, np.pi, 24, endpoint=False)
    axes = np.vstack(
        [np.column_stack([np.cos(a), np.sin(a), np.zeros_like(a)]), [0, 0, 1]]
    )
    # Include inclined planes so overlapping top and side views can be separated in 3D.
    axes = np.vstack(
        [axes]
        + [
            np.column_stack([axes[:-1, :2] * np.cos(b), np.full(len(a), np.sin(b))])
            for b in np.deg2rad([-75, -60, -45, -30, -15, 15, 30, 45, 60, 75])
        ]
    )

    def interval(v):
        x = v @ axes.T
        return np.array([x.min(0), x.max(0)])

    legs = {
        n: interval(v) for n, v in pts.items() if n.startswith("leg_") or n == "pelvis"
    }
    static = np.stack(list(legs.values()))
    rows = []
    for name, q in poses.items():
        if name in ("raised90", "low90"):
            continue
        tf = fk(q)
        moving = {
            n: interval(v @ tf[n][:3, :3].T + tf[n][:3, 3])
            for n, v in local.items()
            if n.startswith(("left_", "right_"))
        }
        arms = np.stack(list(moving.values()))
        gaps = np.maximum(
            arms[:, None, 0] - static[None, :, 1], static[None, :, 0] - arms[:, None, 1]
        ).max(-1)
        i, j = np.unravel_index(gaps.argmin(), gaps.shape)
        rows.append([name, list(moving)[i], list(legs)[j], float(gaps[i, j])])
    with open("checks/arm_gap.csv", "w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["pose", "arm", "leg", "lower_bound_mm"])
        w.writerows(rows)
    report["min_sampled_arm_base_bound_mm"] = min(r[-1] for r in rows)
    for kind in ("contacts", "box_contacts"):
        with open("checks/" + kind + ".csv") as f:
            hits = list(csv.DictReader(f))
        failures = [h for h in hits if h.get("adjacent") != "True"]
        report[kind + "_low90"] = len([h for h in failures if h["pose"] == "low90"])
        report[kind + "_other_nonadjacent"] = len(
            [h for h in failures if h["pose"] != "low90"]
        )
        report[kind + "_adjacent_neutral"] = len(
            [h for h in hits if h.get("adjacent") == "True" and h["pose"] == "neutral"]
        )
    return report


r = measure(Path("."), "RB-008")
Path("checks/measurements.json").write_text(json.dumps(r, indent=2) + "\n")
assert r["contacts_other_nonadjacent"] == r["box_contacts_other_nonadjacent"] == 0
assert r["min_sampled_arm_base_bound_mm"] > 0
