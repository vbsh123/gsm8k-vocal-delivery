from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from v2 import split_reasoning as split
from v2 import complete_reasoning as paper
from v2.utils import digest, write_json


class SplitTest(unittest.TestCase):
    def test_partition_and_cached_fits(self):
        import diffa_transfer_six as six
        expected = {(t, a) for t in paper.PLANS if t != paper.TRACK for a in paper.jobs(t)}
        jobs = [j for h in split.HOSTS for j in split.jobs(h)]
        self.assertEqual(len(jobs), 21)
        self.assertEqual(set(jobs), expected)
        self.assertEqual([sum(split.SIZES[t] for t, a in split.jobs(h)) for h in split.HOSTS],
                         [2070, 1250, 1660])
        for t, a in jobs:
            if t == paper.TEMP or a in ("natural-happy", "natural-sad") and t == "gsm8k":
                self.assertEqual(split.owner(t, a), "diffa")
            if t in (paper.MULTI, "math500"):
                source = SimpleNamespace(source=t, first=a.split("-")[1])
                self.assertEqual(split.owner(t, a), six.owner(source))

    def test_only_original_worker_in_repo_with_lock(self):
        with TemporaryDirectory() as tmp:
            proc = Path(tmp)
            (proc / "cwd").symlink_to(split.ROOT)
            (proc / "fd").mkdir()
            cmd = proc / "cmdline"
            cmd.write_bytes(b"python\0-u\0-m\0v2.complete_reasoning\0run\0")
            self.assertFalse(split.original_worker(proc))
            (proc / "fd/7").symlink_to(split.OUT / "worker.lock")
            self.assertTrue(split.original_worker(proc))
            cmd.write_bytes(b"python\0-u\0-m\0v2.complete_reasoning\0summary\0")
            self.assertFalse(split.original_worker(proc))

    def test_wrong_host_before_input_or_gpu(self):
        with TemporaryDirectory() as tmp, patch.object(split, "SIX", Path(tmp)):
            write_json(Path(tmp) / "assignment.json", {"host": "vox"})
            with self.assertRaisesRegex(ValueError, "different six-task"):
                split.check("kimi")

    def test_saved_transfer_direction_and_steered_resume(self):
        import torch
        from contextlib import nullcontext
        with TemporaryDirectory() as tmp, patch.object(paper, "OUT", Path(tmp)):
            plan = dict(instruction="Q", test_ids=["a"], bank={"a": {"question": "A"}})
            run = paper.make_run("math500", plan, {"neutral": "n.wav"})
            write_json(run.root / "plan.json", plan)
            write_json(run.root / "audio.json", {})
            cache = Path(tmp) / "six"
            write_json(cache / "plan.json", {"reasoning": "test"})
            fit = cache / "fits/math500/sad"
            write_json(fit / "protocol.json", dict(run=digest(cache / "plan.json"),
                                                   task="math500", emotion="sad", budget=512))
            vector = torch.ones(4096)
            torch.save(dict(direction=vector, protocol=digest(fit / "protocol.json")), fit / "direction.pt")
            def steer(layer, v, strength):
                self.assertEqual((layer, strength), (31, 1.0))
                self.assertTrue(torch.equal(vector, v))
                return nullcontext()
            model = SimpleNamespace(steer=steer, generate=lambda path, prompt: {"response": path + prompt})
            first = paper.answers(run, "steered-sad", model, None, six_cache=cache)
            self.assertEqual(first[0]["response"], "n.wavQ\n\nA")
            self.assertEqual(first, paper.answers(run, "steered-sad", None, None, six_cache=cache))
            write_json(fit / "protocol.json", {"changed": True})
            with self.assertRaisesRegex(ValueError, "changed"):
                paper.answers(run, "steered-sad", None, None, six_cache=cache)

    def test_handoff_refuses_overlap(self):
        with TemporaryDirectory() as tmp, patch.object(split, "OUT", Path(tmp)), patch.object(paper, "verify"):
            for task in paper.PLANS:
                write_json(Path(tmp) / task / "plan.json", {})
            write_json(Path(tmp) / "gsm8k/natural-terrified/answers/q.json", {})
            with self.assertRaisesRegex(ValueError, "Already started"):
                split.check("diffa")
