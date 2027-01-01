import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

from v2 import kimi_written_remaining as job
from v2.utils import digest, write_json


class WrittenRemaining(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        original = root / "original"
        bank = {str(i): dict(prompt=f"Prompt {i}", instruction_id_list=["c"] * (3 if i < 2 else 2))
                for i in range(541)}
        clips = dict.fromkeys(job.prior.STYLES_ALL, "clip")
        write_json(original / "plan.json", dict(bank={str(q): bank[str(q)] for q in range(33, 541)},
                   styles=list(clips), budget=1024, audio=clips, input_order="text-first", seed=42))
        write_json(original / "model.json", {"model": "kimi"})
        with ZipFile(root / "clips.zip", "w"):
            pass
        self.enterContext(patch.multiple(job, OUT=root / "new", PLAN=digest(original / "plan.json"),
                                         MODEL=digest(original / "model.json")))
        self.enterContext(patch.multiple(job.prior, OUT=original, BUNDLE=root / "clips.zip"))
        self.enterContext(patch.object(job.prior.ifeval, "examples", return_value=bank))
        self.audio = self.enterContext(patch.object(job.prior, "written_audio", return_value=clips))

    def test_only_new_ids_and_all_five_styles(self):
        p = job.prepare()
        self.assertEqual(p, job.prepare())
        self.assertEqual(len(p["records"]), 165)
        self.assertEqual({(r["prompt"], r["style"]) for r in p["records"]},
                         {(f"Prompt {i}", s) for i in range(33) for s in job.prior.STYLES_ALL})
        self.assertEqual((p["budget"], p["input_order"], p["seed"]), (1024, "text-first", 42))
        self.assertEqual(digest(job.OUT / "model.json"), job.MODEL)
        self.assertEqual(digest(job.prior.OUT / "plan.json"), job.PLAN)

    def test_reject_different_audio_or_model(self):
        self.audio.return_value = {}
        with self.assertRaisesRegex(ValueError, "clips"):
            job.prepare()
        write_json(job.prior.OUT / "model.json", {})
        with self.assertRaisesRegex(ValueError, "model.json"):
            job.prepare()
