"""Read back the solver's free-base model. Compare it to independent statics."""

import json
import re
from pathlib import Path

import numpy as np

raw = Path("checks/import.log").read_text()
statics = json.loads(Path("checks/statics.json").read_text())["neutral"]
mass = float(re.search(r"floating .*?mass=([\d.]+)", raw)[1])
com = np.fromstring(re.search(r"subtree COM \(([^)]+)", raw)[1], sep=" ")
assert abs(statics["mass_kg"] - mass) < 1e-6
delta = np.linalg.norm(com - statics["com_m"])
assert delta < 1e-6
print("MuJoCo / URDF", mass, "kg, COM delta (m)", delta)
