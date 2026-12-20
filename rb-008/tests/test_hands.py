import unittest
from unittest.mock import Mock

import numpy as np

from missions.benchmark import TESTS, UpperPolicy, grade, sequences, trial
from missions.body import ARMS, FINGERS, UPPER, Body
from missions.dexterity import DEFAULT_GRIP, handle_trial, prepare
from missions.grip import optimize
from missions.practice import cases


class HandsTests(unittest.TestCase):
    def test_legacy_order_and_rejection(self):
        body = Body()
        self.assertEqual(UPPER[:14], ARMS)
        self.assertEqual(len(set(FINGERS)), 28)
        self.assertEqual(body.upper_state().shape, (42,))
        for bad in [np.zeros(27), np.ones(28), np.full(28, np.nan)]:
            with self.assertRaises(ValueError):
                body.step(np.ones(14) * 0.01, bad)
            self.assertEqual(body.data.time, 0)
            self.assertFalse(body.target.any())

    def test_opposite_hand_stays_open(self):
        body = Body()
        self.assertTrue(handle_trial(body, "close", "right")["success"])
        self.assertLess(np.max(abs(body.upper_state()[14:28])), 0.01)
        self.assertGreater(np.min(abs(body.upper_state()[28:])), 0.35)
        self.assertTrue(handle_trial(body, "open", "right")["success"])

    def test_fingertip_contact(self):
        body = prepare("point", "left", TESTS[0])
        result = handle_trial(body, "point", "left")
        self.assertTrue(result["success"])
        self.assertEqual(result["contacts"], ["left_index_3"])

    def test_load_and_release(self):
        for side in ("left", "right"):
            body = prepare("lift", side, TESTS[1])
            still = handle_trial(body, "lift", side, lambda *_: np.zeros(42))
            self.assertFalse(still["success"])
            plan = (("lift", side), ("lower", side))
            result = trial(plan, TESTS[1], None, DEFAULT_GRIP)
            self.assertTrue(result["success"])
            lift, release = result["commands"]
            self.assertGreaterEqual(lift["hold_frames"], 8)
            self.assertGreater(lift["height_m"], 0.006)
            self.assertTrue(lift["handle_contacts"])
            self.assertLess(release["height_m"], 0.002)

    def test_holdout_and_tuning(self):
        for test in TESTS:
            for key in ["mass", "distance"]:
                self.assertNotIn(test[key], [row[key] for row in cases()])
        result = optimize(lambda gain: 1 - (gain - 0.73) ** 2)
        self.assertGreaterEqual(
            result["history"][-1]["min_height_m"], result["history"][0]["min_height_m"]
        )

    def test_contact_score_and_regression(self):
        rows = [
            dict(plan=p, scenario=c, success=True) for c in TESTS for p in sequences()
        ]
        self.assertTrue(grade(rows)["qualified"])
        rows[0]["success"] = False
        self.assertFalse(grade(rows)["qualified"])
        rows[0]["success"] = True
        rows[3]["success"] = False
        self.assertTrue(grade(rows)["qualified"])
        rows[7]["success"] = False
        self.assertFalse(grade(rows)["qualified"])

    def test_no_teacher_fallback(self):
        model, camera = Mock(), Mock()
        camera.frame.return_value = np.zeros((224, 336, 3), np.uint8)
        policy = UpperPolicy(model, camera)
        body = Body()
        model.get_action.return_value = ({"arms": np.zeros((1, 16, 42))}, {})
        for _ in range(4):
            self.assertEqual(policy(body, "close").shape, (42,))
        model.get_action.assert_called_once()
        self.assertEqual(
            model.get_action.call_args.args[0]["state"]["arms"].shape, (1, 1, 42)
        )
        model.get_action.return_value = ({"arms": np.zeros((1, 16, 14))}, {})
        with self.assertRaises(ValueError):
            policy(body, "open")
