"""Cosmetic trim in the local coordinates of each existing loft, in mm."""

import numpy as np


def trim(put, link, name, mesh, heights, R, origin):
    """Map thin, closed strips onto the triangles of a loft without moving its vertices."""
    count = mesh.shape[1]

    def sample(angle, h, offset):
        # Barycentric interpolation on the diagonal used by model.bridge.
        i = np.clip(np.searchsorted(heights, h) - 1, 0, len(heights) - 2)
        z = ((h - heights[i]) / (heights[i + 1] - heights[i]))[..., None]
        f = angle * (count / (2 * np.pi))
        k = np.floor(f).astype(int)
        t = (f - k)[..., None]
        j, next_j = k % count, (k + 1) % count
        a, b, c, d = mesh[i, j], mesh[i, next_j], mesh[i + 1, next_j], mesh[i + 1, j]
        p = (
            a * (1 - np.maximum(t, z))
            + b * np.maximum(t - z, 0)
            + c * np.minimum(t, z)
            + d * np.maximum(z - t, 0)
        )
        out = np.stack((np.cos(angle), np.sin(angle), np.zeros_like(h)), axis=-1)
        return p + out * offset

    def stripe(label, mat, angle, h, loop=False, relief=0.67):
        # Two sides of the stripe run around or along the body panel.
        a, b = np.broadcast_arrays(angle, h)
        assert heights[0] <= b.min() and b.max() <= heights[-1]
        top = sample(a, b, relief)
        base = sample(a, b, -0.8)
        pts = np.stack([base[:, 0], base[:, 1], top[:, 1], top[:, 0]], axis=1).reshape(
            -1, 3
        )
        faces = []
        for i in range(len(a) if loop else len(a) - 1):
            next_i = (i + 1) % len(a)
            for j in range(4):
                u, v = 4 * i + j, 4 * i + (j + 1) % 4
                x, y = 4 * next_i + j, 4 * next_i + (j + 1) % 4
                faces.extend([(u, v, y), (u, y, x)])
        if not loop:
            m = len(pts) - 4
            faces.extend([(0, 2, 1), (0, 3, 2), (m, m + 1, m + 2), (m, m + 2, m + 3)])
        faces = np.array(faces)
        x, y, z = pts[faces].transpose(1, 0, 2)
        if (x * np.cross(y, z)).sum() < 0:
            faces = faces[:, ::-1]
        put(link, name + "_" + label, mat, pts @ R.T + origin, faces, kind="skin")

    def band(mat, at, width, drift=0):
        a = np.arange(count)[:, None] * (2 * np.pi / count)
        stripe("edge", mat, a, at + np.array([[0, width]]) + drift * np.cos(a), True)

    def slash(mat, at, angle, length, width, tilt=0):
        t = np.linspace(-1, 1, 18)[:, None]
        end = np.sqrt(1 - np.maximum(0, (abs(t) - 0.77) / 0.23) ** 2 * 0.96)
        stripe(
            "mark",
            mat,
            angle + length * t / 2,
            at + tilt * t + end * width * np.array([[-0.5, 0.5]]),
        )

    side = 1 if link.startswith("left") else -1
    if name == "crown":
        band("brass", 190, 3)
        band("wine", 197, 4)
    elif name == "visor":
        band("brass", 114, 3.5)
    elif name == "mantle":
        band("garnet", 330, 3.2)
        band("brass", 338, 2.6)
        for i in range(3):
            slash("slate", 537, -0.79 + i * 0.091, 0.064, 5.5, 10)
    elif name == "pauldron":
        band("wine", 91, 13, -8)
        band("brass", 110, 3, -8)
    elif name == "arm":
        band("garnet", 274, 30)
        band("brass", 305, 3)
    elif name == "gauntlet":
        band("brass", 316, 4, -6)
        band("slate", 327, 2.8, -6)
        for i in range(3):
            slash("slate", 157 + i * 19, side * 2.02, 0.76 - i * 0.105, 7, side * 11)
    elif name == "deck":
        band("brass", 22, 4)
    elif name == "thigh":
        band("garnet", 288, 33, -17)
        band("brass", 325, 4, -17)
    elif name == "blade":
        band("wine", 130, 13, -15)
        band("brass", 150, 3.6, -15)
        # Tapered side inlay follows the arc, clear of the knee and ankle.
        t = np.linspace(0, 1, 65)[:, None]
        for s in (-1, 1):
            stripe(
                "sweep",
                "slate",
                s * (1.90 + 0.45 * t + (1 - 0.88 * t) * np.array([[-0.065, 0.065]])),
                192 + t * 382,
            )
    elif name == "instep":
        band("slate", -69, 3)
