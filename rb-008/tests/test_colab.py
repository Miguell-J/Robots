import json
import struct
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from missions import colab


def checkpoint(parent, step):
    folder = parent / f"checkpoint-{step}"
    folder.mkdir(parents=True)
    for key, value in {
        "config": {"model_type": "Gr00tN1d7"},
        "embodiment_id": {"new_embodiment": 10},
        "processor_config": {"test": 1},
        "statistics": {"test": 1},
        "trainer_state": {"global_step": step},
    }.items():
        colab.report(folder / f"{key}.json", **value)
    head = json.dumps(
        {"x": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}
    ).encode()
    (folder / "model.safetensors").write_bytes(
        struct.pack("<Q", len(head)) + head + b"data"
    )
    return folder


class ColabTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "drive"
        self.work = Path(tmp.name) / "local"
        self.work.mkdir()
        self.origin = checkpoint(self.root / colab.LEGACY, 200)
        (self.root / colab.LEGACY / "checkpoint-300").mkdir()

    def test_quota(self):
        self.assertEqual(colab.schedule(200, 28 * colab.GB), (800, 400))
        self.assertEqual(colab.schedule(300, 15 * colab.GB), (700, 700))
        with self.assertRaises(RuntimeError):
            colab.schedule(0, 13 * colab.GB)

    def test_interruption(self):
        self.assertEqual(colab.select(self.root, self.work), (200, self.origin))
        folder = self.work / "run-test"
        mid = checkpoint(folder / "training", 400)
        colab.report(
            folder / "start.json",
            offset=200,
            revision=colab.REVISION,
            pairs=colab.PAIRS,
        )
        self.assertEqual(colab.select(self.root, self.work), (600, mid))
        dest = self.root / colab.DEST / folder.name
        with patch("missions.colab.shutil.copytree", side_effect=OSError):
            with self.assertRaises(OSError):
                colab.publish(mid, dest)
        self.assertFalse((dest / mid.name).exists())
        saved = colab.publish(mid, dest)
        self.assertEqual(colab.select(self.root, self.work), (600, saved))
        (saved / "model.safetensors").write_bytes(b"")
        self.assertEqual(colab.select(self.root, self.work), (600, mid))

    def test_one_click_and_rerun(self):
        def render(command, **kwargs):
            command[-1].write_bytes(b"test")
            return SimpleNamespace(returncode=0)

        calls = []

        def simulate(command, **kwargs):
            self.assertIn("--weights-only", command)
            self.assertEqual(command[command.index("--steps") + 1], "800")
            self.assertEqual(command[command.index("--from-weights") + 1], self.origin)
            out = command[command.index("--out") + 1]
            self.assertFalse(out.exists())
            calls.append(out)
            checkpoint(out, 400)
            checkpoint(out, 800)
            process = unittest.mock.MagicMock()
            process.__enter__.return_value = process
            process.poll.side_effect = [None, 0]
            process.returncode = 0
            return process

        (self.work / f"pairs-{colab.PAIRS}").mkdir()
        with (
            patch(
                "missions.colab.setup", return_value=(Path("repo"), Path("python"))
            ) as setup,
            patch(
                "missions.colab.shutil.disk_usage",
                return_value=SimpleNamespace(free=100 * colab.GB),
            ),
            patch("missions.colab.subprocess.Popen", side_effect=simulate),
            patch(
                "missions.colab.subprocess.run",
                side_effect=render,
            ) as eval_run,
            patch("missions.colab.time.sleep"),
        ):
            colab.run_all(self.root, self.work, "fake")
            colab.run_all(self.root, self.work, "fake")
        self.assertEqual(len(calls), 1)
        setup.assert_called_once()
        self.assertEqual(eval_run.call_count, 2)
        result = json.loads((self.root / colab.DEST / "modelo.json").read_text())
        self.assertEqual(
            colab.select(self.root, self.work), (1000, self.root / result["checkpoint"])
        )
        self.assertEqual(colab.valid_step(self.origin), 200)

    def test_bad_source(self):
        (self.origin / "model.safetensors").write_bytes(b"")
        with self.assertRaises(RuntimeError):
            colab.select(self.root, self.work)
        self.assertEqual(colab.select(self.work, self.work), (0, None))


class CurriculumTests(unittest.TestCase):
    def test_upgrade_and_restart(self):
        from missions import curriculum as flow

        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "drive"
            work = Path(tmp) / "local"
            v1 = root / colab.DEST
            previous = checkpoint(v1 / "run-a", 800)

            def set_width(folder, n):
                group = {"arms": {"mean": [0] * n}}
                colab.report(
                    folder / "statistics.json",
                    new_embodiment=dict(state=group, action=group),
                )

            set_width(previous, 14)
            colab.report(previous.parent / "start.json", offset=200)
            colab.report(
                v1 / "modelo.json",
                steps=1000,
                checkpoint=str(previous.relative_to(root)),
            )
            self.assertEqual(flow.select(root, work), (1000, previous))
            called = []

            def run(command, **kwargs):
                folder = command[command.index("--out") + 1]
                if "missions.grip" in command:
                    colab.report(folder, gain=0.71)
                elif "missions.practice" in command:
                    (folder / "meta").mkdir(parents=True)
                    colab.report(folder / "meta/scenarios.json", grip=0.71)
                else:
                    self.assertIn("missions.benchmark", command)
                    folder.mkdir()
                    colab.report(folder / "trials.json", trials=[])
                    colab.report(
                        folder / "results.json",
                        controller="GR00T",
                        total=24,
                        passed=12,
                        qualified=False,
                    )

            def train(command, env, job, dest, offset, interval, goal):
                self.assertIn("--hands", command)
                self.assertEqual(command[command.index("--from-weights") + 1], previous)
                self.assertEqual(command[command.index("--steps") + 1], "4000")
                self.assertEqual((offset, interval, goal), (1000, 2000, 5000))
                called.append(dest)
                for step in (2000, 4000):
                    local = checkpoint(job, step)
                    set_width(local, 42)
                    path = colab.publish(local, dest)
                    self.assertEqual(flow.select(root, work), (step + 1000, path))
                return path

            with (
                patch.object(
                    flow, "setup", return_value=(Path("repo"), Path("python"))
                ) as setup,
                patch.object(flow, "train", side_effect=train),
                patch("missions.curriculum.subprocess.run", side_effect=run),
                patch(
                    "missions.curriculum.shutil.disk_usage",
                    return_value=SimpleNamespace(free=100 * colab.GB),
                ),
            ):
                flow.run_all(root, work, "fake")
                flow.run_all(root, work, "fake")
            self.assertEqual(len(called), 1)
            setup.assert_called_once()
            self.assertEqual(flow.baseline(root), previous)
            result = json.loads((root / flow.VERSION / "modelo.json").read_text())
            self.assertEqual(result["steps"], 5000)
            self.assertFalse(result["qualified"])
