import io
import json
import struct
import sys
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from missions.checkpoints import checkpoints, verify
from missions.train import main


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.ckpt = self.root / "checkpoint-200"
        self.ckpt.mkdir()
        for name in (
            "config",
            "processor_config",
            "statistics",
            "embodiment_id",
            "trainer_state",
        ):
            (self.ckpt / f"{name}.json").write_text('{"global_step":200}')
        header = json.dumps({"a": {"data_offsets": [0, 4]}}).encode()
        self.weights = self.ckpt / "model-00001-of-00001.safetensors"
        self.weights.write_bytes(struct.pack("<Q", len(header)) + header + b"abcd")
        (self.ckpt / "model.safetensors.index.json").write_text(
            json.dumps(
                {"weight_map": {"a": self.weights.name}, "metadata": {"total_size": 4}}
            )
        )

    def test_weights_only(self):
        self.assertEqual(verify(self.ckpt), 200)
        with self.assertRaises(FileNotFoundError):
            verify(self.ckpt, resume=True)
        for name in ("optimizer.pt", "scheduler.pt", "rng_state.pth"):
            (self.ckpt / name).write_bytes(b"state")
        self.assertEqual(verify(self.ckpt, resume=True), 200)

    def test_incomplete_files(self):
        self.weights.write_bytes(self.weights.read_bytes()[:-1])
        with self.assertRaises(ValueError):
            verify(self.ckpt)
        self.weights.unlink()
        with self.assertRaises(FileNotFoundError):
            verify(self.ckpt)

    def test_existing_output_and_invalid_latest_stop_before_launch(self):
        (self.root / "checkpoint-300").mkdir()
        (self.root / "checkpoint-staging").mkdir()
        self.assertEqual(
            checkpoints(self.root), [self.root / "checkpoint-300", self.ckpt]
        )
        for extra in ([], ["--resume"], ["--resume", "--from-weights", str(self.ckpt)]):
            with (
                patch.object(
                    sys,
                    "argv",
                    [
                        "train",
                        "--data",
                        "x",
                        "--repo",
                        "x",
                        "--out",
                        str(self.root),
                        *extra,
                    ],
                ),
                redirect_stderr(io.StringIO()),
                patch("missions.train.subprocess.run") as run,
            ):
                with self.assertRaises(SystemExit) as exc:
                    main()
                self.assertEqual(exc.exception.code, 2)
                run.assert_not_called()
        self.assertTrue(self.weights.exists())
