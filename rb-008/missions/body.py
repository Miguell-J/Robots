"""Build a floating 69-axis Robbie directly from the approved geometry."""

from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from rl.control import ARMATURE, DT, JOINTS, LEGS, MODEL, SUBSTEPS, URDF, LegController

SIDES = ("left", "right")
ARMS = tuple(
    f"{s}_{part}_joint"
    for s in SIDES
    for part in (
        "shoulder_yaw",
        "shoulder_roll",
        "upper_arm",
        "forearm",
        "forearm_roll",
        "wrist_pitch",
        "hand",
    )
)
FINGERS = tuple(
    f"{side}_{digit}_{i}_joint"
    for side in SIDES
    for digit in ("index", "middle", "ring", "little", "thumb")
    for i in range(1, 3 if digit == "thumb" else 4)
)
UPPER = ARMS + FINGERS
BODY = MODEL / "rb-008.urdf"


def robot_spec(visuals=False):
    root = ET.parse(BODY).getroot()
    base = ET.parse(URDF)
    root.insert(0, base.find("link[@name='world']"))
    root.insert(1, base.find("joint[@name='root_joint']"))
    if visuals:
        ET.SubElement(
            ET.SubElement(root, "mujoco"),
            "compiler",
            discardvisual="false",
            strippath="false",
            meshdir=str(MODEL),
        )
    spec = mj.MjSpec.from_string(ET.tostring(root, encoding="unicode"))
    # Three coincident hinges per shoulder. Place all three on the massive
    # upper arm, in the original order. MuJoCo fuses the two empty frames.
    for side in SIDES:
        axes = []
        for part in ("shoulder_yaw", "shoulder_roll", "upper_arm"):
            b = spec.body(f"{side}_{part}")
            if not np.array_equal(b.quat, [1, 0, 0, 0]) or (axes and np.any(b.pos)):
                raise ValueError("Shoulder frames no longer coincide")
            if part != "upper_arm" and (b.mass or b.geoms):
                raise ValueError("Expected an empty shoulder frame")
            j = b.joints[0]
            axes.append(
                dict(
                    name=j.name,
                    type=j.type,
                    axis=j.axis.copy(),
                    range=j.range.copy(),
                    limited=j.limited,
                    damping=j.damping,
                )
            )
            j.delete()
        for axis in axes:
            b.add_joint(**axis)
    spec.worldbody.add_geom(
        name="floor",
        type=mj.mjtGeom.mjGEOM_PLANE,
        size=[0, 0, 0.1],
        rgba=[0.28, 0.32, 0.37, 1],
    )
    return spec


def scene(visuals=False, distance=0.0, rail=None, shift=(0.0, 0.0)):
    spec = robot_spec(visuals)
    for side, y in zip(SIDES, (0.34, -0.34)):
        spec.worldbody.add_geom(
            name=side + "_pad",
            type=mj.mjtGeom.mjGEOM_SPHERE,
            size=[0.045, 0, 0],
            pos=[distance + 0.938, y + shift[0], 1.14 + shift[1]],
            rgba=[1, 0.35, 0.03, 1],
        )
    if rail is not None:
        side, mass = rail
        if side not in SIDES or not 0.02 <= mass <= 0.2:
            raise ValueError("Invalid guided handle")
        sign = 1 if side == "left" else -1
        if visuals:
            # Visualize the vertical guide at the outer end of the slide.
            spec.worldbody.add_geom(
                type=mj.mjtGeom.mjGEOM_CYLINDER,
                size=[0.004, 0.42, 0],
                pos=[0.817, sign * 0.329, 0.42],
                contype=0,
                conaffinity=0,
                rgba=[0.42, 0.48, 0.54, 1],
            )
            spec.worldbody.add_geom(
                type=mj.mjtGeom.mjGEOM_CYLINDER,
                size=[0.012, 0.005, 0],
                pos=[0.817, sign * 0.329, 0.67],
                contype=0,
                conaffinity=0,
                rgba=[0.42, 0.48, 0.54, 1],
            )
        handle = spec.worldbody.add_body(
            name="handle", pos=[0.772, sign * 0.284, 0.685]
        )
        handle.add_joint(
            name="travel",
            type=mj.mjtJoint.mjJNT_SLIDE,
            axis=[0, 0, 1],
            limited=True,
            range=[0, 0.12],
            damping=1,
        )
        handle.add_geom(
            name="bar",
            type=mj.mjtGeom.mjGEOM_CAPSULE,
            fromto=[-0.045, -sign * 0.045, 0, 0.045, sign * 0.045, 0],
            size=[0.009, 0, 0],
            mass=mass,
            rgba=[0.1, 0.85, 0.7, 1],
        )
    # Optical axis is forward and down, mounted just beyond the visor.
    spec.body("head").add_camera(
        name="front", pos=[0.20, 0, 0.10], xyaxes=[0, -1, 0, 0.61, 0, 0.7924], fovy=85
    )
    m = spec.compile()
    if (m.nq, m.nv) != ((77, 76) if rail else (76, 75)) or not np.isclose(
        mj.mj_getTotalmass(m), 84.89 + (rail[1] if rail else 0)
    ):
        raise ValueError("Unexpected whole-body topology or mass")
    m.opt.timestep = DT / SUBSTEPS
    m.opt.integrator = mj.mjtIntegrator.mjINT_IMPLICITFAST
    if visuals:
        visual = m.geom_group == 1
        m.geom_rgba[visual, :3] **= 1 / 2.2
        m.geom_rgba[(m.geom_type == mj.mjtGeom.mjGEOM_BOX) & ~visual, 3] = 0
        m.vis.quality.offsamples = 2
        m.vis.headlight.ambient[:] = 0.55
    return m


class Body:
    def __init__(self, distance=0.0, rail=None, shift=(0.0, 0.0)):
        self.rail = rail
        m = self.model = scene(distance=distance, rail=rail, shift=shift)
        self.distance = distance
        self.record = None
        self.data = mj.MjData(m)
        self.legs = LegController()
        root = ET.parse(BODY)
        names = ARMS + tuple(
            j.get("name")
            for j in root.findall("joint")
            if j.get("name") not in JOINTS + ARMS
        )
        if names[17:] != FINGERS:
            raise ValueError("Unexpected finger joint order")
        limits = [root.find(f"joint[@name='{n}']/limit") for n in names]
        self.effort, self.speed = (
            np.array([float(lim.get(k)) for lim in limits])
            for k in ("effort", "velocity")
        )
        self.low, self.high = (
            np.array([float(lim.get(k)) for lim in limits[:14]])
            for k in ("lower", "upper")
        )
        self.hand_low, self.hand_high = (
            np.array([float(lim.get(k)) for lim in limits[17:]])
            for k in ("lower", "upper")
        )
        self.bar = m.geom("bar").id if rail else None
        self.q, self.v = (
            np.array([getattr(m.joint(n), attr)[0] for n in names])
            for attr in ("qposadr", "dofadr")
        )
        self.leg_q, self.leg_v = (
            np.array([getattr(m.joint(n), attr)[0] for n in JOINTS])
            for attr in ("qposadr", "dofadr")
        )
        self.feet = [m.body(f"leg_{leg}_foot").id for leg in LEGS]
        # Simulation gains, reflected inertia and gravity compensation. The waist
        # stays at zero throughout. The v1 policy leaves the hands open.
        m.dof_armature[self.leg_v] = ARMATURE
        m.dof_armature[self.v] = [0.08] * 14 + [0.1] * 3 + [0.01] * 28
        self.kp = np.array(
            [180, 200, 200, 155, 60, 45, 35] * 2 + [300, 40, 40] + [6] * 28
        )
        self.kd = np.array([18, 20, 20, 12, 5, 4, 3] * 2 + [28, 4, 4] + [0.4] * 28)
        self.pads = {m.geom(s + "_pad").id: s for s in SIDES}
        self.floor = m.geom("floor").id
        self.target = np.zeros(45)
        self.reset()

    def reset(self):
        mj.mj_resetData(self.model, self.data)
        self.legs.target.fill(0)
        self.target.fill(0)
        self.touched = set()
        self.contacts = set()
        self.gripping = set()
        self.peak_speed = self.peak_effort = 0.0
        mj.mj_forward(self.model, self.data)

    def state(self):
        return self.data.qpos[self.q[:14]].astype(np.float32)

    def upper_state(self):
        return np.concatenate([self.state(), self.data.qpos[self.q[17:]]]).astype(
            np.float32
        )

    def step(self, command, fingers=None):
        command = np.asarray(command, dtype=float)
        if (
            command.shape != (14,)
            or not np.isfinite(command).all()
            or np.any(command < self.low)
            or np.any(command > self.high)
        ):
            raise ValueError("Invalid arm joint targets")
        if fingers is not None:
            fingers = np.asarray(fingers, dtype=float)
            if (
                fingers.shape != (28,)
                or not np.isfinite(fingers).all()
                or np.any(fingers < self.hand_low)
                or np.any(fingers > self.hand_high)
            ):
                raise ValueError("Invalid finger joint targets")
            limit = DT * self.speed[17:] * 0.45
            self.target[17:] += np.clip(fingers - self.target[17:], -limit, limit)
        self.gripping.clear()
        m, d = self.model, self.data
        delta = DT * self.speed[:14] * 0.45
        self.target[:14] += np.clip(command - self.target[:14], -delta, delta)
        for _ in range(SUBSTEPS):
            qd = d.qvel[self.v]
            tau = (
                d.qfrc_bias[self.v]
                + self.kp * (self.target - d.qpos[self.q])
                - self.kd * qd
            )
            tau = np.clip(tau, -self.effort, self.effort)
            tau[(abs(qd) >= self.speed) & (tau * qd > 0)] = 0
            d.qfrc_applied[self.v] = tau
            legs = self.legs.torque(d.qpos[self.leg_q], d.qvel[self.leg_v])
            d.qfrc_applied[self.leg_v] = legs
            mj.mj_step(m, d)
            self.peak_speed = max(
                self.peak_speed,
                max(abs(d.qvel[self.v]) / self.speed),
                max(abs(d.qvel[self.leg_v]) / self.legs.speed),
            )
            self.peak_effort = max(
                self.peak_effort,
                max(abs(tau) / self.effort),
                max(abs(legs) / self.legs.effort),
            )
            pairs = d.contact.geom
            for pair in pairs[
                (pairs[:, 0] != self.floor) & (pairs[:, 1] != self.floor)
            ]:
                a, b = pair
                if b in self.pads or b == self.bar:
                    a, b = b, a
                side = self.pads.get(a)
                name = m.body(m.geom_bodyid[b]).name
                if (
                    a == self.bar
                    and name + "_joint" in FINGERS
                    and name.startswith(self.rail[0] + "_")
                ):
                    self.gripping.add(name.split("_")[1])
                    continue
                if not side or not name.startswith(
                    tuple(
                        side + "_" + s
                        for s in ("index", "middle", "ring", "little", "thumb", "hand")
                    )
                ):
                    raise RuntimeError(
                        f"Unexpected collision {m.body(m.geom_bodyid[a]).name} / {name}"
                    )
                self.touched.add(side)
                self.contacts.add(name)
        mj.mj_forward(m, d)
        if self.peak_speed > 1 or self.peak_effort > 1:
            raise RuntimeError("Nominal speed or effort exceeded")
        if self.record is not None:
            self.record.append(d.qpos.copy())
        if (
            np.any(d.warning.number)
            or not np.isfinite(d.qpos).all()
            or d.body("pelvis").xmat[8] < 0.97
            or d.qpos[2] < 0.69
        ):
            raise RuntimeError("Unstable simulation")
