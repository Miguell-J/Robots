import unittest

import numpy as np
from gymnasium.utils.env_checker import check_env

from rl.control import DT, LegController
from rl.env import RobbieEnv


class ControlTests(unittest.TestCase):
    def test_bad_actions_leave_target_unchanged(self):
        c = LegController()
        for bad in [np.zeros(23), np.full(24, np.nan), np.full(24, np.inf)]:
            with self.assertRaises(ValueError):
                c.set_action(bad)
            np.testing.assert_array_equal(c.target, 0)

    def test_slew_effort_and_braking(self):
        c = LegController()
        for sign in (1.0, -1.0):
            for _ in range(30):
                previous = c.target.copy()
                c.set_action(np.full(24, sign * 10))
                self.assertTrue(
                    np.all(abs(c.target - previous) <= c.speed * DT + 1e-10)
                )
            np.testing.assert_allclose(c.target, c.high if sign > 0 else c.low)
            q = np.full(24, -sign * 10)
            np.testing.assert_allclose(c.torque(q, sign * c.speed), 0)
            np.testing.assert_allclose(c.torque(q, -sign * c.speed), sign * c.effort)


class SimulationTests(unittest.TestCase):
    def test_gym_and_seed(self):
        env = RobbieEnv("walk")
        check_env(env, skip_render_check=True)
        action = np.linspace(-0.2, 0.2, 24, dtype=np.float32)
        env.reset(seed=8)
        first = env.step(action)
        env.reset(seed=8)
        second = env.step(action)
        np.testing.assert_allclose(first[0], second[0])
        self.assertEqual(first[1:], second[1:])
        self.assertTrue(0.1 <= first[4]["target_vx"] <= 0.4)

    def test_ten_seconds_standing(self):
        env = RobbieEnv()
        env.reset(seed=8)
        for i in range(500):
            obs, reward, fallen, truncated, info = env.step(np.zeros(24))
            self.assertTrue(env.observation_space.contains(obs))
            self.assertTrue(np.isfinite(reward))
            self.assertFalse(fallen)
            self.assertEqual(truncated, i == 499)
            self.assertEqual(info["feet"], 6)
            self.assertAlmostEqual(info["height"], 0.73, delta=0.001)
            self.assertGreater(info["upright"], 0.999)
        self.assertAlmostEqual(env.data.time, 10.0)

    def test_tilt_terminates_before_horizon(self):
        env = RobbieEnv()
        env.reset()
        # Rotate by 180 degrees around x above the floor to isolate tilt.
        env.data.qpos[2:7] = [2, 0, 1, 0, 0]
        _, reward, fallen, truncated, _ = env.step(np.zeros(24))
        self.assertTrue(fallen)
        self.assertFalse(truncated)
        self.assertLess(reward, 0)
