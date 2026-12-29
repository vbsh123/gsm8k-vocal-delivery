import fcntl
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile

from v2 import reasoning_delivery as delivery


class DeliveryTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        out = patch.object(delivery, "OUT", self.root)
        out.start()
        self.addCleanup(out.stop)
        self.plan = dict(settings={"budget": 512}, instruction="Solve", collection_ids=["b", "a"],
                         test_ids=["held"], bank={"a": {"question": "Q1"}, "b": {"question": "Q2"},
                                                "held": {"question": "test", "answer": "42"}})
        self.folder = self.root / "gsm8k" / "angry"
        delivery.freeze(self.folder / "protocol.json", {"seed": 42})
        self.calls = []

        def generate(path, prompt):
            self.calls.append((path, prompt))
            return {"response": "response"}

        self.model = SimpleNamespace(settings=self.plan["settings"], generate=generate)

    def generate(self, model=None):
        return delivery.complete("gsm8k", self.plan, "angry", "angry.wav", model)

    def test_resume_does_not_generate_test_rows(self):
        self.assertEqual(delivery.TOTAL, 6420)
        self.assertEqual(len(delivery.SIZES) * len(set(delivery.STYLES)), 25)
        self.assertFalse(self.generate())
        self.assertTrue(self.generate(self.model))
        self.assertEqual(self.calls, [("angry.wav", "Solve\n\nQ2"), ("angry.wav", "Solve\n\nQ1")])
        file = self.folder / "answers/a.json"
        self.assertIsNone(delivery.read(file)["vector"])
        file.unlink()
        self.assertTrue(self.generate(self.model))
        self.assertTrue(self.generate())
        self.assertEqual(len(self.calls), 3)
        self.assertEqual(self.calls[2], self.calls[1])

    def test_reject_wrong_configuration_or_steered_cache(self):
        self.model.settings = {"budget": 1024}
        with self.assertRaises(ValueError):
            self.generate(self.model)
        self.assertFalse(self.calls)
        self.model.settings = self.plan["settings"]
        self.generate(self.model)
        f = self.folder / "answers/a.json"
        delivery.write_json(f, dict(delivery.read(f), vector="bad"))
        with self.assertRaises(ValueError):
            self.generate()

    def test_changed_plan_or_recording(self):
        delivery.write_json(self.root / "gsm8k/plan.json", self.plan)
        with patch.object(delivery.paper, "OUT", self.root), self.assertRaises(ValueError):
            delivery.load_plans()
        bundle = self.root / "wrong.zip"
        with ZipFile(bundle, "w") as z:
            z.writestr("neutral.wav", b"not the original")
        with patch.object(delivery, "BUNDLE", bundle), self.assertRaises(ValueError):
            delivery.clips()

    def test_launch_lease(self):
        with patch.object(delivery, "prepare"), patch.object(delivery.subprocess, "Popen") as launch:
            with (self.root / "launch.lock").open("a") as lease:
                fcntl.flock(lease, fcntl.LOCK_EX)
                delivery.start()
                launch.assert_not_called()
            delivery.start()
            launch.assert_called_once()
            self.assertIsInstance(launch.call_args.kwargs["pass_fds"][0], int)
            self.assertTrue(launch.call_args.kwargs["start_new_session"])
