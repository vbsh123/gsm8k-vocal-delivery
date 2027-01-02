from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch
from xml.etree import ElementTree

from v2 import spoken_pair as job, kimi_spoken
from v2.tests.test_raw_bbh_pilot import audio
from v2.utils import lock


class SpokenPairTest(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(redirect_stdout(StringIO()))
        self.enterContext(patch.multiple(job, OUT=root/"pair", ROOT=root/"repo", LOG=root/"run.log"))
        self.enterContext(patch.multiple(job.media, ROOT=root/"repo", RAM=root/"ram"))
        job.media.RAM.mkdir()
        self.enterContext(patch.object(job.prior, "OUT", root/"previous"))
        self.enterContext(patch.object(job.reasoning, "LEASE", root/"lease"))
        self.task = job.BBH[0]

    def test_raw_ssml_keeps_question_and_order(self):
        for task in job.BBH:
            q = "((1 - -2) * (4 + 5)) =" if task == self.task else "When & where?\nOptions:\n(A) 4\n(B) 5"
            data = kimi_spoken.inputs(task, {"id": {"question": q}}, "Solve the problem below.",
                                      ["id"], job.media.STYLES, raw=True)
            self.assertEqual(len(data["requests"]), 5)
            for req in data["requests"].values():
                self.assertEqual("".join(ElementTree.fromstring(req["ssml"]).itertext()), q)
            self.assertEqual({r["prompt"] for r in data["records"]}, {"Solve the problem in the audio."})

    def test_same_audio_for_both_and_resume(self):
        req = kimi_spoken.inputs(self.task, {"id":{"question":"(2 * -2) ="}}, "Solve the problem below.",
                                 ["id"], job.media.STYLES, raw=True)
        plan = dict(req, model="diffa", layer=31, benchmark=self.task)
        with patch.object(job.media, "reasoning_plan", return_value=plan), \
             patch.object(job.recordings.azure, "synthesize", return_value=audio()) as synth:
            job.prepare_raw(self.task)
            job.prepare_raw(self.task)
            self.assertEqual(synth.call_count, 5)
        first, second = [job.folder(m, self.task) for m in job.LAYERS]
        self.assertEqual((first/"audio").resolve(), (second/"audio").resolve())
        self.assertEqual(job.verify_audio(first, plan), job.verify_audio(second, plan))
        self.assertEqual(json.loads((second/"plan.json").read_text()), dict(plan,
                         model="kimi", layer=22, input_order="text-first"))
        next((first/"audio").glob("*.wav")).write_bytes(b"other")
        with self.assertRaises(ValueError):
            job.generate("kimi", self.task)

    def test_no_second_queue_and_no_leapfrogging_existing_worker(self):
        with lock(job.OUT/"worker.lock"), patch.object(job.subprocess,"Popen") as launch:
            job.start(job.TASKS)
            launch.assert_not_called()
        def verify(phase, model, task):
            if phase != "audio":
                with self.assertRaises(BlockingIOError), lock(job.prior.OUT/"worker.lock"):
                    self.fail("old worker lock is free")
        with patch.object(job, "child", side_effect=verify) as child, patch.object(job.resource,"setrlimit"):
            job.worker([self.task])
            self.assertEqual([c.args[:2] for c in child.call_args_list], [
                ("audio","diffa"),("generate","diffa"),("score","diffa"),
                ("generate","kimi"),("score","kimi")])

    def test_archive_selection_and_missing_uploads(self):
        self.assertEqual(job.missing("gsm8k"), ["kimi-audio.tar.gz"])
        (job.media.RAM/"kimi-gsm8k-audio.tar.gz").touch()
        self.assertEqual(job.missing("gsm8k"), [])
        self.assertEqual(job.gsm_archive(), "kimi-gsm8k-audio.tar.gz")
        failures = []
        with patch.object(job,"child") as child:
            job.schedule(job.TASKS, {t:Mock() for t in job.BBH}, failures)
        self.assertFalse(failures)
        self.assertEqual([c.args[1:] for c in child.call_args_list if c.args[0]=="generate"],
                         [("diffa",t) for t in (*job.BBH,"gsm8k")] + [("kimi",t) for t in job.BBH])

    def test_unmodified_tasks_do_not_use_azure(self):
        for name in (*job.IMPORTS["mathif"], "kimi-audio.tar.gz"):
            (job.media.RAM/name).touch()
        with patch.object(job,"child") as child:
            job.schedule(["mathif", "gsm8k"], {}, [])
        self.assertEqual([c.args for c in child.call_args_list],
                         [(phase, "diffa", task) for task in ("mathif","gsm8k")
                          for phase in ("import","generate","score")])
