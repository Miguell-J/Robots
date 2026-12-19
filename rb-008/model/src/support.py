"""Top view of the measured support polygons. Positive X up, positive Y left."""

import json
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull

case = json.loads(Path("checks/statics.json").read_text())["neutral"]
feet = {n.split("_")[1]: np.array(v[:2]) for n, v in case["feet_m"].items()}
com = np.array(case["com_m"][:2])
svg = [
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1260 462" width="1260" height="462">',
    '<rect width="100%" height="100%" fill="#f7f6f3"/>',
    '<g font-family="sans-serif" fill="#25262a" text-anchor="middle">',
]


def caption(x, y, size, txt, bold=400):
    svg.append(
        f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{bold}">{txt}</text>'
    )


caption(630, 42, 23, "RB-008    /    Margem estática em piso plano", 600)
caption(
    630,
    73,
    16,
    "Vista superior com a frente para cima. O ponto central indica a projeção do centro de massa.",
)
for col, (key, title, active) in enumerate(
    [
        ("six_feet", "Seis apoios", list(feet)),
        ("tripod_A", "Tripé A", ["L1", "R2", "L3"]),
        ("tripod_B", "Tripé B", ["R1", "L2", "R3"]),
    ]
):
    cx = 210 + 420 * col

    def project(p, cx=cx):
        return np.array([cx, 235]) - 122 * p[::-1]

    points = np.array([feet[n] for n in active])
    hull = ConvexHull(points)
    xy = " ".join("%.2f,%.2f" % tuple(project(points[i])) for i in hull.vertices)
    svg.append(
        f'<polygon points="{xy}" fill="#efdee1" stroke="#921837" stroke-width="2"/>'
    )
    eq = hull.equations
    dist = -eq[:, :2] @ com - eq[:, 2]
    i = dist.argmin()
    assert abs(1000 * dist[i] - case[key]["support_margin_mm"]) < 1e-6
    x, y = project(com)
    u, v = project(com + dist[i] * eq[i, :2])
    svg.append(
        f'<path d="M{x},{y} L{u},{v}" stroke="#25262a" stroke-dasharray="5 3" stroke-width="2"/>'
    )
    svg.append(f'<circle cx="{x}" cy="{y}" r="6" fill="#25262a"/>')
    for name, p in feet.items():
        x, y = project(p)
        color = "#921837" if name in active else "#bdbcb9"
        svg.append(f'<circle cx="{x}" cy="{y}" r="7" fill="{color}"/>')
        if name.endswith("2"):
            caption(x + np.sign(x - cx) * 23, y + 5, 14, name)
        else:
            caption(x, y + (-16 if p[0] >= 0 else 26), 14, name)
    caption(cx, 393, 18, title)
    caption(cx, 429, 27, ("%.1f mm" % (1000 * dist[i])).replace(".", ","), 600)
svg.append("</g></svg>")
Path("checks/apoios.svg").write_text("\n".join(svg))
