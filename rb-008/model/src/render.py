import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from model import (
    build,
    corner_normals,
    frames,
    move,
    park,
    parts,
    raised,
    rgb,
)

build()
views = {
    "detalhe": (1520, 1350, 985, -0.51, 0.13, [35, 0, 1477]),
    "joelho": (1320, 1390, 556, -0.45, 0.19, [672, -951, 754]),
    "alcance": (2220, 1760, 3200, -0.79, 0.25, [0, 0, 850]),
    "maos": (1280, 1400, 527, -0.06, 0.16, [666, -350, 829]),
    "planta": (2200, 1580, 3130, 0, np.pi / 2, [0, 0, 830]),
    "ombro": (1280, 1280, 390, -1.38, 0.29, [6, -414, 1470]),
    "geral": (2220, 1760, 3200, -0.56, 0.27, [0, 0, 802]),
    "retrato": (1570, 1750, 1530, -0.65, 0.115, [205, 0, 1210]),
    "frente": (1950, 1460, 3060, 0, 0.025, [0, 0, 920]),
    "perfil": (1570, 1640, 2180, -np.pi / 2, 0.045, [0, 0, 900]),
    "costas": (1860, 1510, 3220, 2.46, 0.31, [0, 0, 836]),
    "olhos": (1440, 1200, 560, -0.31, 0.07, [0, 0, 1720]),
    "estudio": (2220, 1760, 3200, -0.56, 0.27, [0, 0, 802]),
}
for name in sys.argv[2:] or views:
    T = frames(raised if name == "alcance" else park)
    w, h, span, az, el, center = views[name]
    arr = []
    for p in parts:
        if name == "joelho" and not p["link"].startswith("leg_R1_"):
            continue
        if name == "maos" and not p["link"].startswith("right_"):
            continue
        n = p["link"]
        m = p["mat"]
        v = p["V"]
        v = move(T[n], v)
        f = v[p["F"]].reshape(-1, 9)
        shine = {
            "wine": 0.185,
            "garnet": 0.115,
            "slate": 0.095,
            "brass": 0.46,
            "black": 0.07,
            "white": 0.115,
            "alloy": 0.32,
            "light": 0.03,
            "glass": 0.19,
        }[m]
        color = np.r_[(rgb(m) / 255) ** 2.2, shine, 1.45 if m == "light" else 0]
        nn = corner_normals(p, v)
        arr.append(np.column_stack([f, np.tile(color, (len(f), 1)), nn.reshape(-1, 9)]))
    a = np.vstack(arr).astype("f4")
    quality = int(sys.argv[1])
    scale = 1 if quality >= 4 else 0.45
    w, h = int(w * scale), int(h * scale)
    img = subprocess.run(
        [
            os.environ["STUDIO"],
            *map(
                str,
                [
                    w,
                    h,
                    quality,
                    span,
                    az,
                    el,
                    *center,
                    len(a),
                    2
                    if name in ("geral", "retrato", "olhos", "detalhe", "joelho")
                    else 1,
                ],
            ),
        ],
        input=a.tobytes(),
        capture_output=True,
        check=True,
    )
    Image.frombytes("RGB", (w, h), img.stdout).save(
        Path(os.getenv("RENDERS", "renders")) / (name + ".png")
    )
    print(name, flush=True)
