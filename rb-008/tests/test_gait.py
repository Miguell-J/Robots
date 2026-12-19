import json
import unittest

from rl.control import MODEL
from rl.gait import STEPS, TARGET, rollout


class GaitTests(unittest.TestCase):
    def test_saved_policies_replay_on_current_model(self):
        search = json.loads((MODEL.parent / "media/gait.json").read_text())
        self.assertEqual(search["target_m_s"], TARGET)
        for index in (0, 1, 8):
            sample = search["history"][index]
            stats, frames = rollout(sample["params"], record=True)
            self.assertFalse(stats["fallen"])
            self.assertLessEqual(stats["peak_speed_fraction"], 1)
            self.assertLessEqual(stats["peak_effort_fraction"], 1)
            self.assertEqual(len(frames), STEPS)
            self.assertAlmostEqual(stats["x_m"], sample["x_m"], delta=0.05)
        self.assertGreater(stats["x_m"], 1.0)
        self.assertLess(abs(stats["y_m"]), 0.05)
        for foot in range(6):
            self.assertTrue(any(contacts[foot] for _, contacts in frames))
            self.assertTrue(any(not contacts[foot] for _, contacts in frames))
