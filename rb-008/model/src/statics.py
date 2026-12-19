"""Recompute vertical force balance in three postures using analytical gravity moments."""

import json
from pathlib import Path

import numpy as np
from inspection import frame, props, vec
from motion import fk, joints, poses, root
from scipy.optimize import linprog
from scipy.spatial import ConvexHull


def margin(xy, point):
    planes = ConvexHull(xy).equations
    return -np.max(planes[:, :2] @ point + planes[:, 2])


square = np.array([[1, 1], [1, -1], [-1, -1], [-1, 1]])
assert np.isclose(margin(square, [0, 0]), 1)
assert np.isclose(margin(square, [2, 0]), -1)


def evaluate(posture):
    T = fk(poses[posture])
    for t in T.values():
        t[:3, 3] *= 0.001
    J = [j for j in root.findall("joint") if j.get("name").startswith("leg_")]
    feet = {}
    for link in root.findall("link"):
        n = link.get("name")
        if n.endswith("_foot"):
            sole = link.findall("collision")[-1]
            h = vec(sole.find("geometry/box").get("size"))[2] / 2
            feet[n] = (T[n] @ frame(sole) @ [0, 0, -h, 1])[:3]
            assert abs(feet[n][2]) < 1e-8
    body = {}
    for b in root.findall("link"):
        if b.find("inertial") is None:
            continue
        n = b.get("name")
        m, x, _ = props(b.find("inertial"))
        body[n] = m, (T[n] @ np.r_[x, 1])[:3]
    mass = sum(m for m, x in body.values())
    com = sum(m * x for m, x in body.values()) / mass
    gravity = []
    lever = []
    limits = []
    for j in J:
        n = j.find("child").get("link")
        axis = T[n][:3, :3] @ vec(j.find("axis").get("xyz"))
        pivot = T[n][:3, 3]
        descendants = [n]
        for other in J:
            if other.find("parent").get("link") in descendants:
                descendants.append(other.find("child").get("link"))

        def arm(x, p=pivot, a=axis):
            return np.cross(x - p, [0, 0, 1]) @ a

        gravity.append(
            sum(m * 9.81 * arm(x) for k, (m, x) in body.items() if k in descendants)
        )
        lever.append([arm(x) if k in descendants else 0 for k, x in feet.items()])
        limits.append(float(j.find("limit").get("effort")))
    G = np.array(gravity)
    L = np.array(lever)
    A = np.vstack([np.ones(6), np.array(list(feet.values())).T[:2]])
    b = 9.81 * mass * np.r_[1, com[:2]]
    result = {
        "posture": posture,
        "mass_kg": mass,
        "feet_m": {n: v.tolist() for n, v in feet.items()},
        "com_m": com.tolist(),
        "gravity_m_s2": 9.81,
    }
    for case, names in [
        ("six_feet", list(feet)),
        ("tripod_A", ["leg_L1_foot", "leg_R2_foot", "leg_L3_foot"]),
        ("tripod_B", ["leg_R1_foot", "leg_L2_foot", "leg_R3_foot"]),
    ]:
        sol = linprog(
            np.r_[np.zeros(6), 1],
            A_ub=np.column_stack((np.vstack([-L, L]), -np.tile(limits, 2))),
            b_ub=np.r_[-G, G],
            A_eq=np.column_stack([A, np.zeros(3)]),
            b_eq=b,
            bounds=[(0, None if k in names else 0) for k in feet] + [(0, None)],
            method="highs",
        )
        assert sol.success
        f = sol.x[:6]
        tau = G - L @ f
        assert max(abs(A @ f - b)) < 1e-6
        xy = np.array([feet[n][:2] for n in names])
        result[case] = dict(
            support_margin_mm=margin(xy, com[:2]) * 1000,
            force_residual_N_Nm=(A @ f - b).tolist(),
            max_utilization=max(abs(tau / limits)),
            normal_forces_N=dict(zip(feet, f)),
            joint_torques_Nm=dict(zip([j.get("name") for j in J], tau)),
        )
        print(case, sol.x[-1], max(abs(tau)), max(f))
    # Static torque from gravity only, with the same nominal mass per link.
    arms = {}
    for j in joints:
        name = j.get("name")
        if not name.startswith(("left_", "right_")):
            continue
        n = j.find("child").get("link")
        descendants = {n}
        for child in joints:
            if child.find("parent").get("link") in descendants:
                descendants.add(child.find("child").get("link"))
        a = T[n][:3, :3] @ vec(j.find("axis").get("xyz"))
        tau = sum(
            np.cross(p - T[n][:3, 3], [0, 0, -9.81 * m]) @ a
            for k, (m, p) in body.items()
            if k in descendants
        )
        limit = float(j.find("limit").get("effort"))
        arms[name] = dict(gravity_Nm=tau, limit_Nm=limit, utilization=abs(tau) / limit)
    result["arms"] = arms
    return result


results = {name: evaluate(name) for name in ("neutral", "raised", "raised90")}
Path("checks/statics.json").write_text(json.dumps(results, indent=2) + "\n")
for name, r in results.items():
    print(
        name,
        r["com_m"],
        [
            (k, round(r[k]["support_margin_mm"], 2), round(r[k]["max_utilization"], 4))
            for k in ["six_feet", "tripod_A", "tripod_B"]
        ],
        max(r["arms"].items(), key=lambda x: x[1]["utilization"]),
    )
