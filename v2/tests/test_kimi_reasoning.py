import tempfile
import unittest
from contextlib import contextmanager, nullcontext
from pathlib import Path
from unittest.mock import patch

from v2 import kimi_reasoning as queue
from v2.utils import atomic_bytes, digest, write_json


class KimiReasoning(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        out = Path(tmp.name)
        self.enterContext(patch.object(queue, "OUT", out))
        self.run_dir = out / "gsm8k"
        self.styles = ["neutral", *queue.STYLES]
        audio = {}
        for style in self.styles:
            path = self.run_dir / "audio" / (style + ".wav")
            atomic_bytes(path, style.encode())
            audio[style] = digest(path)
            write_json(path.with_suffix(".json"), dict(clip_id=style, audio_sha256=audio[style]))
        self.plan = dict(benchmark="gsm8k", model="kimi", styles=self.styles, budget=512,
                         reasoning_split=dict(collection_ids=["fit"], test_ids=["test"]),
                         audio=audio, bank={"fit": {"question": "fit"}, "test": {"question": "test"}},
                         records=[dict(question_id=q, order="", style=s, clip=s, prompt=q)
                                  for q in ["fit", "test"] for s in self.styles])
        write_json(self.run_dir / "plan.json", self.plan)

    def test_launcher_transfers_lock_until_worker_exit(self):
        import sys
        import time

        # Exercise the real Popen and flock with a CPU-only stand-in worker.
        root = queue.OUT / "sandbox"
        module = root / "v2"
        module.mkdir(parents=True)
        (module / "__init__.py").touch()
        (module / "kimi_reasoning.py").write_text(
            "import sys, time\n"
            "from pathlib import Path\n"
            "assert sys.argv[1:] == ['worker', '--tasks', 'gsm8k']\n"
            "Path('ready').touch()\n"
            "while not Path('finish').exists(): time.sleep(0.02)\n"
        )
        self.enterContext(patch.object(queue, "ROOT", root))
        self.enterContext(patch.object(queue, "PYTHON", Path(sys.executable)))
        self.enterContext(patch.object(queue, "BUNDLE", self.run_dir / "plan.json"))
        self.enterContext(patch.object(queue, "prepare", return_value=self.plan))
        child = queue.start(["gsm8k"])
        try:
            for _ in range(250):
                if (root / "ready").exists() or child.poll() is not None:
                    break
                time.sleep(0.02)
            self.assertTrue((root / "ready").exists(), (queue.OUT / "run.log").read_text())
            with self.assertRaises(BlockingIOError):
                queue.start(["gsm8k"])
        finally:
            (root / "finish").touch()
            child.wait(timeout=5)
        self.assertEqual(child.returncode, 0)
        with queue.lock(queue.OUT / "worker.lock"):
            pass

    def test_all_emotions_and_resume(self):
        import torch
        calls, fits = [], []

        class MockKimi:
            checkpoint = {"revision": "test"}
            settings = {"checkpoint": checkpoint}
            edited = False

            def generate(self, path, prompt):
                calls.append((path.stem, prompt, self.edited))
                return {"response": "ok"}

            @contextmanager
            def steer(self, layer, v, strength):
                assert layer == 22 and strength == 1 and v.tolist() == [1., -1.]
                self.edited = True
                yield
                self.edited = False

        def measure(name, model, paths, prompt, emotion, layer):
            fits.append((name, paths["neutral"].stem, paths[emotion].stem, prompt, layer))
            return dict(delta=torch.tensor([1., -1.]), step=2)

        with patch("v2.experiment.backend", return_value=MockKimi()), \
                patch("v2.experiment.gpu", nullcontext), patch("v2.divergence.measure", measure):
            for _ in range(2):
                for s in queue.STYLES:
                    queue.generate("gsm8k", self.plan, s)
        self.assertEqual(fits, [("kimi", "neutral", s, "fit", 22) for s in queue.STYLES])
        self.assertCountEqual(calls, [(s, "test", False) for s in self.styles]
                              + [("neutral", "test", True)] * 4)
        for arm, folder, style in queue.folders(self.run_dir):
            self.assertEqual(queue.answers(self.run_dir, self.plan, folder, style),
                             [{"question_id": "test", "response": "ok"}])

    def test_wrong_record_rejected(self):
        r = self.plan["records"][5]
        path = self.run_dir / "natural/answers" / (queue.experiment.row_id(r) + ".json")
        write_json(path, dict(record=dict(r, prompt="different"), response="wrong"))
        with self.assertRaises(ValueError):
            queue.answers(self.run_dir, self.plan, self.run_dir/"natural", "neutral")

    def test_unknown_choice_cohort(self):
        from v2.benchmarks import temporal_sequences
        bank = {k: dict(question=k, answer="(A)") for k in ("a","b")}
        with patch.object(temporal_sequences, "examples", return_value=bank):
            with self.assertRaisesRegex(ValueError, "Wrong BBH"):
                queue.inputs(queue.TEMP, None, self.run_dir)

    def test_failure_to_grade_does_not_stop_next_arm(self):
        import subprocess
        def runner(command, **kwargs):
            if "score" in command:
                raise subprocess.CalledProcessError(1, command)
        with patch.object(queue, "lock", return_value=nullcontext()), \
                patch.object(queue.subprocess, "run", side_effect=runner) as run, \
                patch.object(queue, "export") as export:
            queue.worker(["gsm8k"])
        self.assertEqual(run.call_count, 8)
        export.assert_called_once()
