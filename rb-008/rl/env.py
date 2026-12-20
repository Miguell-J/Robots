"""CPU-only Gymnasium environment for the floating-base RB-008."""

import gymnasium as gym
import mujoco as mj
import numpy as np

from .control import ARMATURE, DT, JOINTS, LEGS, SUBSTEPS, URDF, LegController


class RobbieEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, task="stand", max_steps=500):
        if task not in ("stand", "walk") or max_steps < 1:
            raise ValueError("Use stand or walk and a positive episode length")
        self.task = task
        self.max_steps = max_steps
        self.controller = LegController()
        spec = mj.MjSpec.from_file(str(URDF))
        spec.worldbody.add_geom(
            name="floor", type=mj.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.1]
        )
        m = self.model = spec.compile()
        if (m.nq, m.nv, m.ngeom) != (31, 30, 113) or m.jnt_type[
            0
        ] != mj.mjtJoint.mjJNT_FREE:
            raise ValueError(
                "Expected a floating base, 24 joints, 112 boxes and a floor"
            )
        m.opt.timestep = DT / SUBSTEPS
        m.opt.integrator = mj.mjtIntegrator.mjINT_IMPLICITFAST
        ids = [m.joint(name).id for name in JOINTS]
        self.q = m.jnt_qposadr[ids]
        self.v = m.jnt_dofadr[ids]
        self.leg_v, self.legs = self.v, self.controller
        self._velocity = np.empty((SUBSTEPS, len(ids)))
        self._torque = np.empty_like(self._velocity)
        self._qindex = self._index(self.q)
        self._vindex = self._index(self.v)
        m.dof_armature[self.v] = ARMATURE
        self.floor = m.geom("floor").id
        self.feet = [m.body(f"leg_{leg}_foot").id for leg in LEGS]
        self.data = mj.MjData(m)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (24,), dtype=np.float32)
        self.observation_space = gym.spaces.Box(
            -np.inf, np.inf, (116,), dtype=np.float32
        )

    @staticmethod
    def _index(indices):
        # On contiguous URDFs use views, retaining name-based order on others.
        start = int(indices[0])
        if np.array_equal(indices, np.arange(start, start + len(indices))):
            return slice(start, start + len(indices))
        return indices

    def _observation(self):
        d = self.data
        touching = set()
        for contact in d.contact:
            if self.floor in contact.geom and contact.efc_address >= 0:
                touching.update(self.model.geom_bodyid[contact.geom])
        self.contacts = np.array([foot in touching for foot in self.feet])
        return np.concatenate(
            (
                d.qpos[2:7],
                d.qvel[:6],
                d.qpos[self.q],
                d.qvel[self.v],
                self.controller.target,
                self.previous,
                self.contacts,
                self.command,
            )
        ).astype(np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        mj.mj_resetData(self.model, self.data)
        self.controller.target.fill(0)
        self.previous = np.zeros(24)
        self.steps = 0
        self.command = np.zeros(3)
        if self.task == "walk":
            self.command[0] = self.np_random.uniform(0.1, 0.4)
        mj.mj_forward(self.model, self.data)
        return self._observation(), {"target_vx": float(self.command[0])}

    def step(self, action):
        c, d, m = self.controller, self.data, self.model
        c.set_action(action)
        action = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
        q, v = self._qindex, self._vindex
        for i in range(SUBSTEPS):
            tau = c.torque(d.qpos[q], d.qvel[v])
            d.qfrc_applied[v] = tau
            self._torque[i] = tau
            mj.mj_step(m, d)
            self._velocity[i] = d.qvel[v]
        # Keep every 400 Hz sample, but reduce the eight rows in one pass.
        normalized = self._torque / c.effort
        effort = np.mean(normalized**2)
        peak_speed = float(np.max(abs(self._velocity) / c.speed))
        peak_effort = float(np.max(abs(normalized)))
        mj.mj_forward(m, d)
        self.steps += 1
        change = np.mean((action - self.previous) ** 2)
        self.previous = action.copy()
        obs = self._observation()
        if not np.isfinite(obs).all() or np.any(d.warning.number):
            raise FloatingPointError("Invalid MuJoCo transition or solver warning")
        upright = d.body("pelvis").xmat[8]
        height = d.qpos[2]
        fallen = bool(height < 0.45 or upright < 0.65)
        tracking = np.exp(-12 * np.sum((d.qvel[:3] - self.command) ** 2))
        posture = upright * np.exp(-40 * (height - 0.73) ** 2)
        reward = tracking + 0.5 * posture - 0.05 * effort - 0.02 * change - 5 * fallen
        info = {
            "peak_speed": peak_speed,
            "peak_effort": peak_effort,
            "target_vx": float(self.command[0]),
            "vx": float(d.qvel[0]),
            "feet": int(self.contacts.sum()),
            "height": float(height),
            "upright": float(upright),
        }
        return obs, float(reward), fallen, self.steps >= self.max_steps, info
