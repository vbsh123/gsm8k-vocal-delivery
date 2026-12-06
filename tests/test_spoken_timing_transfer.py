import unittest
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory
import fcntl
import subprocess
import sys
import time

import torch
import diffa_spoken_timing_transfer as experiment
from run_queues import diffa_global_priority as priority, if_overnight
from v2.utils import lock


class SpokenTimingTests(unittest.TestCase):
    def test_paired_inputs_same_target_length_and_equal_timing_fixed_point(self):
        plan = experiment.cohort()
        for case in plan["cases"].values():
            target = case["clips"]["terrified"]
            ref = torch.arange(37.0).reshape(1, -1, 1)
            for style in experiment.STYLES:
                src = case["clips"][style]
                self.assertGreaterEqual(case["coverage"], 0.8)
                x = torch.linspace(-1, 1, 45).reshape(1, -1, 1)
                y = experiment.timing.edit_sequence(x, ref, src, target, "timing-only")
                self.assertEqual(y.shape, experiment.uniform(x, 37).shape)
                self.assertTrue(y.isfinite().all())
                self.assertGreaterEqual(experiment.mismatch(src, target), 0)
            self.assertEqual(experiment.mismatch(target, target), 0)
            y = experiment.timing.edit_sequence(ref, ref, target, target, "timing-only")
            torch.testing.assert_close(y, ref, atol=1e-5, rtol=1e-5)

    def test_association_centers_styles_and_keeps_questions_matched(self):
        rows = {s: [] for s in experiment.STYLES}
        for i in range(40):
            for j, s in enumerate(rows):
                delta = i % 2
                flag = lambda b: dict(strict=dict(prompt=b))
                rows[s].append(
                    dict(
                        question=str(i),
                        gap=delta + 10 * j,
                        arms=dict(
                            native=flag(False),
                            uniform=flag(False),
                            phone=flag(bool(delta)),
                        ),
                    )
                )
        for arms in experiment.association(rows).values():
            for label, value in arms.items():
                self.assertAlmostEqual(value["slope"], 100)
                self.assertEqual(value["ci95"], [100, 100])


class GlobalPriorityTests(unittest.TestCase):
    def test_active_standard_worker_resumes_after_priority_releases(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            base = root / "standard"
            base.mkdir()
            gate = root / "priority.lock"
            package = root / "run_queues"
            package.mkdir()
            (package / "__init__.py").touch()
            (package / "if_overnight.py").write_text(
                "from pathlib import Path\nimport time\nPath('started').touch()\ntime.sleep(30)\n"
            )
            with (base / "start.lock").open("a") as file:
                fcntl.flock(file, fcntl.LOCK_EX)
                worker = subprocess.Popen(
                    [
                        sys.executable,
                        "-u",
                        "-m",
                        "run_queues.if_overnight",
                        "diffa",
                        "run",
                    ],
                    cwd=root,
                    start_new_session=True,
                    pass_fds=(file.fileno(),),
                )
            try:
                for _ in range(200):
                    if (root / "started").exists():
                        break
                    time.sleep(0.01)
                self.assertTrue((root / "started").exists())

                def restart(model):
                    self.assertEqual(model, "diffa")
                    self.assertEqual(worker.wait(timeout=2), -15)
                    with self.assertRaises(BlockingIOError):
                        with lock(gate):
                            pass

                with (
                    patch.object(priority, "ROOT", root),
                    patch.object(priority, "GATE", gate),
                    patch.dict(if_overnight.RUNS, diffa=base),
                    patch.object(if_overnight, "start", side_effect=restart) as resume,
                ):
                    with priority.global_priority():
                        resume.assert_called_once()
                    with lock(gate):
                        pass
            finally:
                if worker.poll() is None:
                    worker.terminate()
                worker.wait(timeout=2)
