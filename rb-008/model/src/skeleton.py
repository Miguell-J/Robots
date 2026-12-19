"""Pivot changes in mm. Inertial estimates assume the same mass per link."""

import numpy as np
from scipy.spatial.transform import Rotation as Rot


def fmt(v):
    return " ".join(f"{x:.11g}" for x in v)


def adapt(root, p):
    for side, s in [("left", 1), ("right", -1)]:

        def joint(name, side=side):
            return root.find(f"joint[@name='{side}_{name}_joint']")

        def link(name, side=side):
            return root.find(f"link[@name='{side}_{name}']")

        def mount(name, end):
            joint(name).find("origin").set("xyz", fmt(end * 0.001))

        mount("shoulder_yaw", np.array([0, s * p["shoulder_offset"], 592]))
        for name, child, width in [
            ("upper_arm", "forearm", 152),
            ("forearm", "forearm_roll", 158),
        ]:
            end = np.array(p[name]) * [1, s, 1]
            old = np.fromstring(joint(child).find("origin").get("xyz"), sep=" ") * 1000
            mount(child, end)
            v = end / np.linalg.norm(end)
            if name == "forearm":
                joint(child).find("axis").set("xyz", fmt(v))
            # Transport the old mass distribution by an axial stretch and a rotation.
            u = old / np.linalg.norm(old)
            align = Rot.align_vectors(v, u)[0].as_matrix()
            A = align @ (
                np.eye(3)
                + (np.linalg.norm(end) / np.linalg.norm(old) - 1) * np.outer(u, u)
            )
            inertia = link(name).find("inertial")
            center = inertia.find("origin")
            center.set("xyz", fmt(A @ np.fromstring(center.get("xyz"), sep=" ")))
            tensor = inertia.find("inertia")
            M = np.array(
                [
                    [float(tensor.get("i" + "".join(sorted([x, y])))) for y in "xyz"]
                    for x in "xyz"
                ]
            )
            Q = A @ (np.trace(M) / 2 * np.eye(3) - M) @ A.T
            M = np.trace(Q) * np.eye(3) - Q
            for i, x in enumerate("xyz"):
                for j, y in enumerate("xyz"):
                    if i <= j:
                        tensor.set("i" + x + y, f"{M[i, j]:.11g}")
            seat, beam = link(name).findall("collision")
            seat.find("origin").set("xyz", "0 0 0")
            seat.find("geometry/box").set(
                "size", "0.214 0.220 0.214" if name == "upper_arm" else "0.15 0.16 0.15"
            )
            beam.find("origin").set("xyz", fmt(0.0005 * end))
            beam.find("origin").set(
                "rpy", fmt(Rot.align_vectors(v, [0.0, 0.0, 1.0])[0].as_euler("xyz"))
            )
            beam.find("geometry/box").set(
                "size", fmt(np.array([width, width, np.linalg.norm(end) - 92]) * 0.001)
            )
        mount("wrist_pitch", np.array([34, 0, -73]))
        mount("hand", np.array([0, 0, -34]))
        joint("wrist_pitch").find("origin").set("rpy", "0 -0.48 0")
        joint("hand").find("origin").set("rpy", fmt([0, 0, -0.72 * s]))
        for suffix, size, center in [
            ("forearm_roll", "0.10 0.10 0.11", "0.012 0 -0.032"),
            ("wrist_pitch", "0.062 0.09 0.062", "0 0 0"),
        ]:
            box = link(suffix).find("collision")
            box.find("geometry/box").set("size", size)
            box.find("origin").set("xyz", center)
        for body in root.findall("link"):
            name = body.get("name")
            if not name.startswith(side + "_"):
                continue
            tag = name[len(side) + 1 :]
            if tag != "hand" and not tag.startswith(
                ("index", "middle", "ring", "little", "thumb")
            ):
                continue
            k = p["hand_scale"]
            for origin in body.findall(".//origin") + (
                [] if tag == "hand" else [joint(tag).find("origin")]
            ):
                origin.set("xyz", fmt(k * np.fromstring(origin.get("xyz"), sep=" ")))
            for b in body.findall("collision/geometry/box"):
                b.set("size", fmt(k * np.fromstring(b.get("size"), sep=" ")))
            tensor = body.find("inertial/inertia")
            for key, val in tensor.items():
                tensor.set(key, f"{k * k * float(val):.11g}")
