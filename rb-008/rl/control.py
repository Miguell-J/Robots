"""Leg coordinates and effort-limited position control in SI units."""

import json
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

MODEL = Path(__file__).resolve().parents[1] / "model"
URDF = MODEL / "rb-008_mujoco.urdf"
STATICS = MODEL / "checks" / "statics.json"
LEGS = ("L1", "L2", "L3", "R1", "R2", "R3")
JOINTS = tuple(
    f"leg_{leg}_{part}_joint"
    for leg in LEGS
    for part in ("coxa", "femur", "tibia", "foot")
)
DT = 0.02
SUBSTEPS = 8
# Initial tuning for simulation. Motor and transmission data are still needed.
ARMATURE = np.tile([0.035, 0.060, 0.050, 0.015], 6)
KP = np.tile([700.0, 2200.0, 1600.0, 320.0], 6)
KD = np.tile([45.0, 120.0, 75.0, 18.0], 6)


class LegController:
    def __init__(self):
        root = ET.parse(URDF)
        limits = [root.find(f"joint[@name='{name}']/limit") for name in JOINTS]
        self.low, self.high, self.effort, self.speed = (
            np.array([float(limit.attrib[key]) for limit in limits])
            for key in ("lower", "upper", "effort", "velocity")
        )
        torques = json.loads(STATICS.read_text())["neutral"]["six_feet"][
            "joint_torques_Nm"
        ]
        self.bias = np.array([torques[name] for name in JOINTS])
        self.target = np.zeros(len(JOINTS))

    def set_action(self, action):
        action = np.asarray(action, dtype=float)
        if action.shape != self.target.shape or not np.isfinite(action).all():
            raise ValueError("Expected 24 finite joint commands")
        a = np.clip(action, -1.0, 1.0)
        desired = np.where(a >= 0, a * self.high, -a * self.low)
        delta = self.speed * DT
        self.target += np.clip(desired - self.target, -delta, delta)
        np.clip(self.target, self.low, self.high, out=self.target)

    def torque(self, q, qd):
        tau = KP * (self.target - q) - KD * qd + self.bias
        tau = np.clip(tau, -self.effort, self.effort)
        # Permit braking even above the nominal speed.
        return np.where((np.abs(qd) >= self.speed) & (tau * qd > 0), 0.0, tau)
