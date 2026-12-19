"""RB-008 surface geometry. Sections and pivots are expressed in millimetres."""

import json
import struct
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from finish import trim
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation
from skeleton import adapt

rev = "rb-008"
variant = "RB-008"
P = json.loads(Path("parameters.json").read_text())
root = ET.parse("src/reference.urdf").getroot()

adapt(root, P)
parts = []
X, Y, Z = np.eye(3)
ORIGIN = np.zeros(3)
park = {}
raised = {s + "_forearm_joint": P["raised_elbow_rad"] for s in ("left", "right")}


def vec(s):
    return np.array(list(map(float, s.split())))


def frame(e):
    T = np.eye(4)
    T[:3, 3] = vec(e.find("origin").get("xyz"))
    T[:3, :3] = Rotation.from_euler("xyz", vec(e.find("origin").get("rpy"))).as_matrix()
    return T


def frames(pose):
    T = {"pelvis": np.eye(4)}
    T["pelvis"][2, 3] = 730
    for j in root.findall("joint"):
        m = frame(j)
        m[:3, 3] *= 1000
        m[:3, :3] = m[:3, :3] @ rot(
            vec(j.find("axis").get("xyz")), pose.get(j.get("name"), 0)
        )
        T[j.find("child").get("link")] = T[j.find("parent").get("link")] @ m
    return T


endpoints = {
    j.find("parent").get("link"): frame(j)[:3, 3] * 1000 for j in root.findall("joint")
}


def unit(v):
    return v / np.linalg.norm(v)


def basis(z, y=Y):
    z = unit(np.array(z, float))
    if abs(z @ y) > 0.99:
        y = Z
    x = unit(np.cross(y, z))
    return np.column_stack((x, np.cross(z, x), z))


def rot(axis, theta):
    return Rotation.from_rotvec(axis * theta).as_matrix()


def put(n, name, m, v, f, kind="frame", group="", shift=ORIGIN):
    assert m in P["colors"]
    v = np.asarray(v)
    f = np.asarray(f, dtype=int)
    a, b, c = v[f].transpose(1, 0, 2)
    vol = np.sum(a * np.cross(b, c)) / 6
    assert vol > 0, (n, name, vol)
    parts.append(
        dict(
            link=n,
            name=name,
            mat=m,
            V=v,
            F=f,
            vol=vol,
            kind=kind,
            group=group,
            shift=np.asarray(shift),
        )
    )


def bridge(f, a, b, k, reverse=False):
    for i in range(k):
        j = (i + 1) % k
        for t in [(a + i, a + j, b + j), (a + i, b + j, b + i)]:
            f.append(t[::-1] if reverse else t)


def corner_normals(p, v):
    F = p["F"]
    g = v[F]
    N = np.cross(g[:, 1] - g[:, 0], g[:, 2] - g[:, 0])
    N /= np.linalg.norm(N, axis=1)[:, None]
    nn = np.tile(N[:, None, :], (1, 3, 1))
    if len(F) > 78:
        # Angle-weighted vertex normals, split across sharp edges.
        order = np.argsort(F.ravel())
        edges = np.roll(g, -1, axis=1) - g
        edges /= np.linalg.norm(edges, axis=2, keepdims=True)
        weights = np.arccos(np.clip((-edges * np.roll(edges, 1, axis=1)).sum(2), -1, 1))
        accum = np.zeros_like(nn)
        normals = nn.reshape(-1, 3)
        ids = F.ravel()
        if (
            p["name"]
            in (
                "helmet",
                "crown",
                "visor",
                "jaw",
                "pauldron",
                "pectoral",
                "scapula",
                "abdomen",
                "thorax",
                "shield",
                "brow",
                "clavicle",
            )
            or len(F) >= 200
        ):
            count = np.bincount(ids)
            starts = np.cumsum(count) - count
            flat = accum.reshape(-1, 3)
            for i in range(min(max(count), 20)):
                mask = count[ids] > i
                other = order[starts[ids[mask]] + i]
                nbr = normals[other]
                flat[mask] += (
                    nbr
                    * (weights.ravel()[other] * ((normals[mask] * nbr).sum(1) > 0.75))[
                        :, None
                    ]
                )
            length = np.linalg.norm(accum, axis=2, keepdims=True)
            nn = np.where(length > 1e-7, accum / np.maximum(length, 1e-8), nn)
    return nn


def move(t, V):
    return V @ t[:3, :3].T + t[:3, 3]


def fmt(x):
    return " ".join(f"{i:.11g}" for i in x)


def stl(path, tri):
    a, b, c = tri.transpose(1, 0, 2)
    N = np.cross(b - a, c - a)
    N /= np.linalg.norm(N, axis=1)[:, None]
    data = np.zeros(len(a), dtype="(3,)f4,(3,3)f4,u2")
    data["f0"] = N
    data["f1"] = tri
    Path(path).write_bytes(
        b"Robbie RB-008 mm".ljust(80, b" ") + struct.pack("<I", len(a)) + data.tobytes()
    )


def rgb(m):
    return np.array(list(bytes.fromhex(P["colors"][m])))


def surface(
    n,
    name,
    mat,
    rows,
    R=np.eye(3),
    c=ORIGIN,
    power=2.5,
    N=48,
    steps=3,
    bend=None,
    kind="skin",
):
    """Sections (height, x, y, x radius, y radius), with a continuous tangent."""
    a = np.array(rows, float)
    t = np.linspace(0, 2 * np.pi, N, endpoint=False)
    u, v = np.cos(t), np.sin(t)
    r = (abs(u) ** power + abs(v) ** power) ** (-1 / power)
    u *= r
    v *= r
    h = np.r_[
        np.concatenate(
            [
                np.linspace(low, h, steps, endpoint=False)
                for low, h in zip(a[:-1, 0], a[1:, 0])
            ]
        ),
        a[-1, 0],
    ]
    x, y, rx, ry = PchipInterpolator(a[:, 0], a[:, 1:])(h).T
    xx = x[:, None] + rx[:, None] * u
    yy = y[:, None] + ry[:, None] * v
    zz = h[:, None] + 0 * u
    if bend:
        zz = zz + bend(u, v, h[:, None])
    pts = np.stack((xx, yy, zz), axis=-1).reshape(-1, 3)
    F = []
    for i in range(len(h) - 1):
        bridge(F, N * i, N * (i + 1), N)
    end = N * (len(h) - 1)
    lo = len(pts)
    pts = np.vstack([pts, pts[:N].mean(0), pts[-N:].mean(0)])
    for j in range(N):
        k = (j + 1) % N
        F.extend([(lo, k, j), (lo + 1, end + j, end + k)])
    put(n, name, mat, pts @ R.T + c, F, kind=kind)
    if kind == "skin":
        trim(put, n, name, pts[:-2].reshape(len(h), N, 3), h, R, c)


def oval(n, name, m, c, radii, R=np.eye(3), p=2.25, N=36, kind="frame"):
    a, b, h = radii
    rows = [
        (h * np.sin(t), 0, 0, a * np.cos(t), b * np.cos(t))
        for t in np.linspace(-1.546, 1.546, 17)
    ]
    surface(n, name, m, rows, R, np.asarray(c), p, N, 1, kind=kind)


# The front plates use local X across the body and local Y upwards.
FACE = np.column_stack((Y, Z, X))


def cap(n, name, mat, center, axis, a, b, depth, edge, power=3.6, kind="skin", N=32):
    """Rounded rectangular pad. Center lies on the mounting face."""
    d, r = depth, edge
    surface(
        n,
        name,
        mat,
        [
            (0, 0, 0, a - r, b - r),
            (r * 0.6, 0, 0, a, b),
            (d - r, 0, 0, a, b),
            (d - 0.32 * r, 0, 0, a - 0.25 * r, b - 0.25 * r),
            (d, 0, 0, a - r, b - r),
        ],
        axis,
        np.array(center),
        power,
        N,
        1,
        kind=kind,
    )


def hub(n, name, c, axis, radius, half, face="wine", rim="white", sides=(-1, 1)):
    """Coaxial joint with a graphite seat, thin annulus and inset cover."""
    c = np.array(c)

    def disk(tag, mat, start, stop, r, edge):
        cap(
            n,
            name + tag,
            mat,
            c + direction * start,
            basis(direction),
            r,
            r,
            stop - start,
            edge,
            2,
            "drive",
            40,
        )

    direction = axis
    disk("", "black", -half, half, radius, radius * 0.12)
    for s in sides:
        direction = axis * s
        disk("_bezel", rim, half - 2, half + 3, radius * 0.76, 1.6)
        disk("_seal", "glass", half + 2, half + 5, radius * 0.65, 1)
        disk("_cap", face, half + 4, half + 8, radius * 0.57, 1.9)
        if name in ("knee", "elbow", "lift"):
            disk(
                "_inlay",
                "brass" if name != "lift" else "slate",
                half + 7.5,
                half + 8.5,
                radius * 0.42,
                0.35,
            )
            disk(
                "_center",
                "garnet" if name != "lift" else "black",
                half + 8.1,
                half + 8.9,
                radius * 0.376,
                0.32,
            )


def head():
    cap(
        "neck_yaw", "collar", "black", [0, 0, -10], np.eye(3), 57, 57, 75, 6, 2, "drive"
    )
    cap("neck_yaw", "ring", "alloy", [0, 0, 22], np.eye(3), 58, 58, 7, 2, 2)
    n = "head"
    hub(n, "pitch", [0, 0, 20], Y, 41, 47, "black", "alloy")
    # Low, wide helmet. The dark reveal follows the sweep of the face.
    surface(
        n,
        "helmet",
        "garnet",
        [
            (34, 5, 0, 45, 50),
            (45, 6, 0, 73, 78),
            (76, 0, 0, 100, 105),
            (129, -7, 0, 110, 124),
            (202, -10, 0, 112, 128),
            (234, -9, 0, 104, 123),
            (251, -4, 0, 87, 106),
        ],
        power=3.35,
        N=56,
    )
    surface(
        n,
        "crown",
        "white",
        [
            (180, -13, 0, 110, 127),
            (187, -13, 0, 115, 132),
            (220, -10, 0, 119, 134),
            (253, -9, 0, 115, 126),
            (274, -6, 0, 102, 114),
            (285, -4, 0, 78, 92),
            (289, 0, 0, 38, 57),
        ],
        power=3.2,
        N=64,
        bend=lambda u, v, h: 27 * u * (289 - h) / 109,
    )
    hub(n, "temple", [-32, 0, 145], Y, 49, 132, "white", "brass")
    for s in (-1, 1):
        cap(
            n,
            "temple_line",
            "wine",
            [-32, 139 * s, 145],
            basis(s * Y),
            3,
            14,
            2,
            0.65,
            3,
            N=16,
        )
    surface(
        n,
        "seal",
        "black",
        [
            (6, 0, 0, 107, 65),
            (40, 0, 0, 131, 86),
            (69, 0, 0, 133, 87),
            (81, 0, 0, 130, 83),
            (91, 0, 0, 121, 78),
        ],
        FACE,
        [0, 0, 158],
        3.5,
        64,
    )
    surface(
        n,
        "visor",
        "glass",
        [
            (73, 0, 0, 125, 79),
            (82, 0, 0, 130, 82),
            (103, 0, 0, 126, 79),
            (126, 0, 0, 111, 73),
            (137, 0, 0, 84, 60),
            (143, 0, 0, 45, 36),
            (144, 0, 0, 12, 12),
        ],
        FACE,
        [0, 0, 158],
        3.1,
        72,
    )
    for s in (-1, 1):
        cap(
            n,
            "eye",
            "light",
            [135, s * P["eye_spacing"] / 2, 160],
            rot(Z, s * 0.094) @ FACE,
            P["eye_width"] / 2,
            P["eye_height"] / 2,
            9,
            2,
            2.7,
            "instrument",
        )
    # Small asymmetric status mark on the robot's left.
    for i in range(3):
        cap(
            n,
            "status",
            "light",
            [-89 + i * 11, 105, 118],
            basis(Y),
            2,
            3,
            18,
            1,
            2,
            "instrument",
            12,
        )


def body():
    n = "torso"
    # Flexible waist with two short reveals below a wine-coloured core.
    cap(n, "spine", "black", [0, 0, -4], np.eye(3), 95, 105, 372, 12, 2.4, "frame")
    for z, a, b in [(1, 117, 126), (78, 105, 115), (148, 108, 119)]:
        cap(
            n,
            "lumbar",
            "garnet" if z == 1 else "black",
            [0, 0, z],
            np.eye(3),
            a,
            b,
            62,
            10,
            2.8,
        )
    surface(
        n,
        "thorax",
        "wine",
        [
            (192, 0, 0, 107, 119),
            (200, 0, 0, 116, 129),
            (249, 1, 0, 133, 154),
            (386, 4, 0, 148, 185),
            (510, 0, 0, 151, 201),
            (552, 0, 0, 142, 197),
            (597, -3, 0, 120, 173),
            (619, 0, 0, 86, 104),
        ],
        power=3.25,
        N=56,
        bend=lambda u, v, h: 36 * v * v * np.clip((380 - h) / 188, 0, 1),
    )
    for s in (-1, 1):
        cap(
            n,
            "shoulder_seat",
            "black",
            [0, s * 143, 565],
            basis(s * Y),
            74,
            66,
            136,
            14,
            2.4,
            "frame",
        )
    surface(
        n,
        "mantle",
        "white",
        [
            (308, 26, 0, 126, 151),
            (315, 27, 0, 131, 159),
            (359, 20, 0, 141, 177),
            (448, 8, 0, 159, 199),
            (530, 2, 0, 163, 209),
            (576, -3, 0, 152, 202),
            (603, -4, 0, 126, 181),
            (621, -4, 0, 89, 123),
            (623, 0, 0, 74, 98),
        ],
        power=3.05,
        N=64,
        bend=lambda u, v, h: (
            (104 * v * v + 36 * (1 - u)) * np.clip((539 - h) / 231, 0, 1)
            - 26 * v * v * np.clip((h - 530) / 93, 0, 1)
        ),
    )
    # One small vertical instrument. Three matching slots at the back.
    cap(n, "badge", "glass", [152, 0, 478], FACE, 18, 56, 19, 4, 3)
    cap(n, "pulse", "light", [170, 0, 496], FACE, 4, 22, 2, 0.75, 3, "instrument", 20)
    cap(n, "dot", "brass", [170, 0, 446], FACE, 5, 5, 2, 0.8, 2, N=20)
    for z in (454, 476, 498):
        cap(
            n,
            "vent",
            "black",
            [-136, 0, z],
            basis(-X),
            5,
            69,
            25 + (z - 454) / 9,
            2.5,
            3,
            N=24,
        )
    cap(n, "neck_seat", "glass", [0, 0, 609], np.eye(3), 79, 81, 21, 6, 2)
    n = "pelvis"
    cap(
        n, "chassis", "black", [0, 0, -79], np.eye(3), 311, 223, 114, 16, 4, "frame", 56
    )
    cap(n, "belt", "white", [0, 0, -45], np.eye(3), 326, 238, 43, 7, 4, N=56)
    surface(
        n,
        "deck",
        "wine",
        [
            (5, 0, 0, 317, 228),
            (12, 0, 0, 324, 236),
            (40, 0, 0, 319, 231),
            (76, 0, 0, 281, 206),
            (92, 0, 0, 212, 171),
            (98, 0, 0, 142, 141),
        ],
        power=3.8,
        N=64,
    )
    cap(n, "turntable", "black", [0, 0, 83], np.eye(3), 146, 146, 78, 9, 2, "drive", 56)
    cap(n, "race", "brass", [0, 0, 116], np.eye(3), 147, 147, 9, 3, 2, N=56)
    for i in (-1, 0, 1):
        for s in (-1, 1):
            cap(
                n,
                "socket",
                "black",
                [i * 245, s * 158, 0],
                basis(s * Y),
                73,
                62,
                190,
                10,
                3,
                "frame",
            )
    cap(n, "marker", "glass", [320, 0, -23], FACE, 71, 12, 9, 3, 3)
    cap(n, "line", "light", [328, 0, -23], FACE, 48, 3, 2, 0.7, 3, "instrument")


def leg(n):
    seg = n.split("_")[-1]
    if seg == "foot":
        hub(n, "ankle", ORIGIN, Y, 45, 44, "black", "alloy")
        cap(n, "heel", "black", [0, 0, -87], np.eye(3), 58, 49, 74, 12, 3, "frame")
        cap(n, "sole", "black", [5, 0, -110], np.eye(3), 108, 81, 30, 8, 4, "frame")
        surface(
            n,
            "instep",
            "white",
            [
                (-87, 6, 0, 105, 78),
                (-80, 6, 0, 107, 79),
                (-66, 11, 0, 98, 75),
                (-46, 7, 0, 66, 57),
                (-40, 3, 0, 50, 47),
            ],
            power=3.8,
            bend=lambda u, v, h: -9 * u,
        )
        cap(n, "toe", "wine", [98, 0, -77], FACE, 36, 5, 15, 2, 3)
        return
    R = basis(endpoints[n])
    if seg == "coxa":
        hub(n, "hip", ORIGIN, Z, 68, 57, "wine", "alloy", (1,))
        cap(n, "strut", "black", [15, 0, 0], R, 48, 55, 174, 12, 3, "frame")
        cap(n, "sleeve", "wine", [62, 0, 0], R, 57, 62, 79, 10, 3.5)
    elif seg == "femur":
        hub(n, "lift", ORIGIN, Y, 72, 65, "black", "alloy")
        surface(
            n,
            "spar",
            "black",
            [
                (17, 2, 0, 36, 44),
                (69, 10, 0, 46, 55),
                (210, 16, 0, 38, 46),
                (380, 4, 0, 38, 42),
                (418, 0, 0, 30, 37),
            ],
            R,
            power=3.6,
            N=32,
            kind="frame",
        )
        surface(
            n,
            "thigh",
            "wine",
            [
                (62, -13, 0, 39, 54),
                (80, -15, 0, 54, 66),
                (145, -18, 0, 54, 67),
                (312, -14, 0, 38, 53),
                (373, -9, 0, 31, 48),
                (384, -7, 0, 28, 42),
            ],
            R,
            power=3.6,
            N=36,
            bend=lambda u, v, h: 14 * u,
        )
    else:
        hub(n, "knee", ORIGIN, Y, 75, 66, "wine", "alloy")
        a = P["blade_offset"]
        # Split tibia with a curved outer blade and a slim inner tie.
        surface(
            n,
            "tie",
            "black",
            [
                (22, 5, 0, 32, 41),
                (95, 32, 0, 25, 36),
                (264, 44, 0, 17, 27),
                (602, 35, 0, 14, 21),
                (738, 14, 0, 19, 27),
                (804, 0, 0, 23, 29),
            ],
            R,
            power=3.6,
            N=32,
            kind="frame",
        )
        surface(
            n,
            "blade",
            "white",
            [
                (38, -6, 0, 34, 52),
                (65, -16, 0, 52, 64),
                (160, -a * 0.8, 0, 49, 58),
                (288, -a, 0, 37, 47),
                (520, -a * 0.78, 0, 25, 36),
                (678, -19, 0, 22, 29),
                (734, -9, 0, 18, 26),
            ],
            R,
            power=3.3,
            N=44,
            bend=lambda u, v, h: u * 20,
        )
        surface(
            n,
            "boot",
            "wine",
            [
                (638, -13, 0, 14, 22),
                (705, -8, 0, 32, 34),
                (736, 1, 0, 40, 39),
                (768, 2, 0, 36, 38),
                (795, 0, 0, 29, 34),
            ],
            R,
            power=3.2,
            N=36,
            bend=lambda u, v, h: 28 * u,
        )
        cap(n, "ankle_ring", "black", R[:, 2] * 760, R, 35, 37, 52, 5, 3, "frame")


def arm(n):
    side, seg = n.split("_", 1)
    s = 1 if side == "left" else -1
    if seg == "upper_arm":
        R = basis(endpoints[n])
        hub(n, "shoulder", ORIGIN, Y, 83, 76, "black", "black", ())
        surface(
            n,
            "arm",
            "wine",
            [
                (31, 0, 0, 59, 64),
                (83, 0, 0, 88, 85),
                (143, 1, 0, 91, 84),
                (292, 0, 0, 69, 65),
                (360, 1, 0, 57, 58),
                (411, 0, 0, 52, 48),
            ],
            R,
            power=3.15,
            N=48,
        )
        surface(
            n,
            "pauldron",
            "white",
            [
                (-118, 0, 12 * s, 41, 48),
                (-106, 0, 12 * s, 78, 75),
                (-78, 0, 12 * s, 108, 97),
                (-14, 0, 11 * s, 118, 106),
                (66, 0, 9 * s, 112, 97),
                (118, 0, 5 * s, 99, 90),
                (123, 0, 4 * s, 95, 86),
            ],
            R,
            power=2.85,
            N=56,
            bend=lambda u, v, h: 46 * v * s * (h + 118) / 241,
        )
        hub(n, "badge", R @ [0, 61 * s, 4], R[:, 1], 65, 65, "wine", "brass", (s,))
        if s < 0:
            # Small recessed-style 08 on the right shoulder disc.
            front = np.column_stack((-R[:, 2], -R[:, 0], R[:, 1]))
            front[:, 0] *= s
            front[:, 2] *= s
            front = front @ rot(Z, 1.12)
            origin = R @ [0, s * 133.6, 4]
            for x in (-12, 12):
                cap(
                    n,
                    "id",
                    "white",
                    origin + x * front[:, 0],
                    front,
                    9,
                    16,
                    1,
                    0.35,
                    3.3,
                    N=24,
                )
                for y in [0] if x < 0 else [-7, 7]:
                    cap(
                        n,
                        "counter",
                        "wine",
                        origin + front @ [x, y, 0.7],
                        front,
                        5,
                        12 if x < 0 else 5,
                        0.6,
                        0.2,
                        3,
                        N=20,
                    )
        cap(n, "brace", "black", R[:, 2] * 335, R, 66, 65, 96, 8, 2.7, "frame")
    elif seg == "forearm":
        R = basis(endpoints[n])
        hub(n, "elbow", ORIGIN, Y, 75, 77, "wine", "alloy")
        cap(n, "underarm", "black", R[:, 2] * 44, R, 48, 51, 351, 12, 3, "frame")
        surface(
            n,
            "gauntlet",
            "white",
            [
                (68, 0, 0, 65, 68),
                (84, -3, 0, 85, 85),
                (147, -9, 0, 91, 90),
                (241, -11, 0, 87, 85),
                (337, -4, 0, 69, 69),
                (356, -2, 0, 64, 65),
            ],
            R,
            power=3.15,
            N=52,
            bend=lambda u, v, h: 21 * u,
        )
        surface(
            n,
            "cuff",
            "wine",
            [
                (324, -1, 0, 62, 62),
                (352, 0, 0, 65, 65),
                (394, 0, 0, 62, 63),
                (407, 0, 0, 57, 59),
            ],
            R,
            power=3.1,
            N=40,
            bend=lambda u, v, h: 12 * u,
        )
    elif seg == "forearm_roll":
        R = basis(endpoints[side + "_forearm"])
        cap(n, "wrist", "black", -R[:, 2] * 70, R, 50, 51, 95, 8, 2.5, "drive")
        cap(n, "race", "brass", -R[:, 2] * 15, R, 52, 53, 11, 3, 2.5)
        cap(
            n, "carpus", "black", ORIGIN, basis(endpoints[n]), 40, 45, 85, 8, 3, "drive"
        )
    elif seg == "wrist_pitch":
        hub(n, "flexor", ORIGIN, Y, 31, 45, "black", "alloy")
    elif seg == "hand":
        surface(
            n,
            "palm",
            "black",
            [
                (-93, 0, 0, 19, 42),
                (-76, 0, 0, 24, 47),
                (-32, 0, 0, 27, 48),
                (-10, 0, 0, 22, 38),
                (8, 0, 0, 17, 30),
            ],
            power=3.45,
            kind="frame",
        )
        oval(n, "thumb_base", "black", [3, -s * 42, -36], [16, 19, 26])
        cap(n, "back", "white", [-12, 0, -46], basis(-X), 37, 43, 20, 7, 3.4)
        cap(n, "tab", "wine", [-31, 0, -39], basis(-X), 3, 17, 2, 0.6, 3, N=16)
    else:
        thumb = "thumb" in n
        end = endpoints.get(n, -Z * (27 if thumb else 19))
        if n in endpoints:
            end = end / P["hand_scale"]
        R = basis(end)
        L = np.linalg.norm(end)
        a = 10 if thumb else 8.3
        cap(n, "phalange", "black", -R[:, 2] * 2, R, a, a, L + 3, 3, 3, "frame", 16)
        cap(
            n,
            "nail",
            "white" if seg.endswith("_1") else "alloy",
            R[:, 2] * 3.5,
            R,
            a + 0.6,
            a + 0.45,
            L - 7,
            2,
            3,
            N=16,
        )
    if seg == "hand" or any(
        seg.startswith(f) for f in ("index", "middle", "ring", "little", "thumb")
    ):
        for part in reversed(parts):
            if part["link"] != n:
                break
            part["V"] *= P["hand_scale"]


def build():
    parts.clear()
    head()
    body()
    for elem in root.findall("link"):
        n = elem.get("name")
        if n.startswith("leg_"):
            leg(n)
        elif n.startswith(("left_", "right_")) and "shoulder" not in n:
            arm(n)
    return parts
