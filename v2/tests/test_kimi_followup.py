from contextlib import nullcontext, redirect_stdout
from hashlib import sha256
import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import torch

from v2 import kimi_followup as job
from v2.utils import atomic_bytes, digest, lock, write_json


class Followup(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.log = io.StringIO()
        self.enterContext(redirect_stdout(self.log))
        self.enterContext(patch.multiple(job, OUT=self.root / "out", CACHES=[],
                                         ARCHIVE=self.root / "results.tar.gz",
                                         BUNDLE=self.root / "clips.zip"))
        self.enterContext(patch.object(job.dev.sweep, "OUT", self.root / "sweep"))
        self.enterContext(patch.object(job.dev, "LEASE", self.root / "lease"))
        with ZipFile(job.BUNDLE, "w"):
            pass

    def test_frozen_full_delivery_and_no_fit_ids_in_steering(self):
        bank = {str(i): dict(question=f"Question {i}.", source="s", constraint_desc=["No commas."])
                for i in range(420)}
        self.enterContext(patch.object(job.mathif, "examples", return_value=bank))
        self.enterContext(patch.object(job, "written_audio", return_value={
            style: style for style in ("neutral", *job.STYLES)}))
        fit, test = job.task_split("mathif", bank)
        with self.assertRaisesRegex(ValueError, "210/210"):
            job.prepare()
        key = sha256(json.dumps([sorted(fit), sorted(test)]).encode()).hexdigest()
        with patch.object(job, "SPLIT_HASH", key):
            plan = job.prepare()
            self.assertEqual(plan, job.prepare())
        self.assertEqual(len(job.experiment.natural_records(plan)), 2100)
        self.assertEqual(plan["budget"], 1024)
        self.assertEqual(plan["input_order"], "text-first")
        for r in plan["records"]:
            self.assertEqual(r["prompt"], job.mathif.prompt(bank[r["question_id"]]))
            self.assertEqual(r["style"], r["clip"])
        with self.assertRaises(ValueError):
            job.evaluation.intervention_records(plan, dict(target_ids=fit))

    def test_generate_resume_and_complete_paired_export(self):
        fit, test = ["fit"], ["one", "two"]
        styles = ["neutral", *job.STYLES]
        records = [dict(question_id=q, style=s, clip=s, order="", prompt=q)
                   for q in fit + test for s in styles]
        plan = dict(benchmark="mathif", budget=1024, model="kimi", styles=styles,
                    bank={q: dict(question=q) for q in fit + test}, records=records,
                    reasoning_split=dict(collection_ids=fit, test_ids=test), full_delivery=True)
        write_json(job.OUT / "plan.json", plan)
        self.enterContext(patch.object(job, "prepare", return_value=plan))
        for s in styles:
            path = job.OUT / "audio" / (s + ".wav")
            atomic_bytes(path, s.encode())
            write_json(path.with_suffix(".json"), dict(clip_id=s, audio_sha256=digest(path)))

        class Fake:
            settings = {"checkpoint": "fake"}
            checkpoint = "fake"
            calls = []

            def generate(self, path, prompt):
                self.calls.append((path.stem, prompt))
                return dict(response=prompt)

            def steer(self, layer, direction, strength):
                assert (layer, strength) == (22, 1)
                return nullcontext()

        self.enterContext(patch.object(job.experiment, "gpu", nullcontext))
        self.enterContext(patch.object(job.experiment, "backend", return_value=Fake()))
        self.enterContext(patch.object(job.gc, "collect"))
        measure = self.enterContext(patch("v2.divergence.measure",
                                          side_effect=lambda *args: dict(delta=torch.ones(3584))))
        job.generate()
        self.assertEqual(len(Fake.calls), 15 + 8)
        self.assertEqual(Fake.calls[15:], [("neutral", q) for q in test] * 4)
        self.assertEqual([c.args[3:] for c in measure.call_args_list],
                         [("fit", s, 22) for s in job.STYLES])
        one = next((job.edits()["sad"] / "answers").glob("*.json"))
        one.unlink()
        job.generate()
        self.assertEqual(len(Fake.calls), 24)
        self.assertEqual(measure.call_count, 4)
        def checker(cache, bank, rows):
            return [dict(hard=r["response"] == "fit") for r in rows]
        with patch.object(job.mathif, "score", side_effect=checker):
            job.score()
        job.summary()
        self.assertIn("steered-happy hard N=2 0.00% (+0.00 pp", self.log.getvalue())
        with tarfile.open(job.ARCHIVE) as tar:
            self.assertEqual(len(tar.extractfile("natural/scores.jsonl").readlines()), 15)
            self.assertEqual(sum(n.endswith("scores.jsonl") for n in tar.getnames()), 5)
        spec = job.edits()["sad"] / "intervention.json"
        write_json(spec, dict(job.read(spec), target_ids=fit))
        with self.assertRaisesRegex(ValueError, "intervention"):
            job.score()

    def test_order_and_independent_mathif_after_dev_failure(self):
        self.enterContext(patch.object(job.resource, "setrlimit"))
        done = self.enterContext(patch.object(job, "score"))
        for ret in [0, 1]:
            procs = [subprocess.CompletedProcess("sweep", ret),
                     subprocess.CompletedProcess("mathif", 0)]
            with patch.object(job.subprocess, "run", side_effect=procs) as run:
                with self.assertRaises(subprocess.CalledProcessError) if ret else nullcontext():
                    job.worker()
                self.assertEqual([c.args[0][-2:] for c in run.call_args_list],
                                 [[job.dev.MODULE, "worker"], [job.MODULE, "generate"]])
        self.assertEqual(done.call_count, 2)

    def test_start_skips_duplicate_and_passes_live_lock(self):
        with patch.multiple(job, KIMI=Path(sys.executable), GRADE=Path(sys.executable)), \
                patch.object(job.subprocess, "Popen") as spawn:
            with lock(job.OUT / "worker.lock"):
                job.start()
                spawn.assert_not_called()
            job.start()
            self.assertEqual(len(spawn.call_args.kwargs["pass_fds"]), 1)
            self.assertTrue(spawn.call_args.kwargs["start_new_session"])
