import json
import shutil
import unittest
from importlib.util import find_spec
from unittest.mock import Mock

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from missions.body import ARMS, Body
from missions.planner import ArmPolicy, validate_plan
from missions.run import execute
from missions.skills import reach, touch
from rl.control import MODEL, STATICS


class MissionTests(unittest.TestCase):
    def test_shoulder_frames_and_static_balance(self):
        body = Body()
        m, d = body.model, body.data
        self.assertEqual((m.nq, m.nv), (76, 75))
        report = json.loads(STATICS.read_text())["neutral"]
        np.testing.assert_allclose(
            d.body("pelvis").subtree_com, report["com_m"], atol=1e-6
        )
        self.assertEqual(len(set(body.v) | set(body.leg_v)), 69)
        angles = [0.35, -0.21, 0.16]
        for i, side in enumerate(("left", "right")):
            for name, value in zip(ARMS[i * 7 : i * 7 + 3], angles):
                d.joint(name).qpos[0] = value
            mj.mj_forward(m, d)
            expected = Rotation.from_euler("ZXY", angles).as_matrix()
            np.testing.assert_allclose(
                d.body(side + "_upper_arm").xmat.reshape(3, 3), expected, atol=1e-8
            )

    def test_contact_order_at_station(self):
        body = Body(0.5)
        result = execute(body, ["right", "left"])
        self.assertEqual(result["completed"], ["right", "left"])
        self.assertAlmostEqual(result["x_m"], 0.5, delta=0.05)
        self.assertLess(result["peak_speed_fraction"], 1.0)
        self.assertLess(result["peak_effort_fraction"], 1.0)
        self.assertLess(np.max(abs(body.state())), 0.04)

    def test_plan_is_closed(self):
        for message in (
            "{}",
            '{"targets":["right","right"]}',
            '{"targets":["left"],"code":"x"}',
            '{"targets":["pick"]}',
            '{"targets":[]}',
        ):
            with self.assertRaises(ValueError):
                validate_plan(message)

    def test_invalid_actions_do_not_move(self):
        b = Body()
        for bad in (np.full(14, np.nan), np.zeros(13), np.ones(14) * 6):
            with self.assertRaises(ValueError):
                b.step(bad)
        self.assertEqual(b.data.time, 0)

    def test_wrong_hand_cannot_succeed(self):
        b = Body()
        wrong = reach(b, "right")
        with self.assertRaisesRegex(RuntimeError, "Expected contact"):
            touch(b, "left", lambda body, side: wrong * min(1, body.data.time / 0.95))

    def test_groot_adapter(self):
        cam = Mock()
        cam.frame.return_value = np.zeros((224, 336, 3), np.uint8)
        model = Mock()
        model.get_action.return_value = (
            {"arms": np.zeros((1, 16, 14), np.float32)},
            {},
        )
        policy = ArmPolicy(model, cam)
        b = Body()
        for _ in range(4):
            self.assertEqual(policy(b, "right").shape, (14,))
        model.get_action.assert_called_once()
        obs = model.get_action.call_args.args[0]
        self.assertEqual(obs["state"]["arms"].shape, (1, 1, 14))
        self.assertEqual(obs["video"]["front"].shape, (1, 1, 224, 336, 3))
        model.get_action.return_value = ({"arms": np.zeros((1, 16, 24))}, {})
        with self.assertRaises(ValueError):
            policy(b, "right")

    @unittest.skipUnless(
        find_spec("pyarrow") and shutil.which("ffprobe"),
        "Install requirements-missions.txt and FFmpeg",
    )
    def test_sample(self):
        from missions.dataset import validate

        validate(MODEL.parent / "missions/sample")
