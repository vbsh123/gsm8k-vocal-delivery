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
                assert layer == 22 and strength == 1 and v.tolist() == [1., -1.] * 1792
                self.edited = True
                yield
                self.edited = False

        def measure(name, model, paths, prompt, emotion, layer):
            fits.append((name, paths["neutral"].stem, paths[emotion].stem, prompt, layer))
            return dict(delta=torch.tensor([1., -1.] * 1792), step=2)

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

    def test_resuming_pre_receipt_written_arm(self):
        import json
        from hashlib import sha256

        self.plan["placement"] = "flipped"
        write_json(self.run_dir / "plan.json", self.plan)
        folder = self.run_dir / "steered/angry-L22-answer-divergence-all-x1"
        vector = self.run_dir / "direction.pt"
        atomic_bytes(vector, b"saved vector")
        intervention = dict(vector_sha256=digest(vector), source_benchmark="gsm8k",
                            target_ids=["test"], emotion="angry", layer=22, group="answer",
                            head=None, strength=1., schedule="all", method="divergence")
        write_json(folder / "intervention.json", intervention)
        record = self.plan["records"][5]
        row = dict(record=record, response="ok", plan_sha256=digest(self.run_dir/"plan.json"),
                   audio_sha256=self.plan["audio"]["neutral"])
        path = folder / "answers" / (queue.experiment.row_id(record)+".json")
        write_json(path, row)
        old = digest(path)
        rows = [dict(question_id="test", response="ok")]
        checksum = sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
        def skip():
            return queue.completed_legacy_arm(self.run_dir, self.plan, "angry", vector)
        self.assertFalse(skip())
        write_json(self.run_dir/"scores/steered-angry.json",
                   dict(response_hash=checksum, scores={"strict-match": [True]}))
        self.assertTrue(skip())
        self.assertEqual(digest(path), old)
        for key in ("response", "plan_sha256", "audio_sha256"):
            write_json(path, dict(row, **{key: "changed"}))
            with self.assertRaises(ValueError):
                skip()
        write_json(path, dict(row, intervention_sha256="wrong"))
        self.assertFalse(skip())  # goes to standard per-answer validation
        write_json(path, row)
        atomic_bytes(vector, b"different")
        with self.assertRaisesRegex(ValueError, "intervention differs"):
            skip()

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

    def test_speech_preserves_structure_and_options(self):
        say = queue.kimi_spoken.transcript
        self.assertEqual(say(queue.MULTI, "((-2 - 5 * -5) + 3) ="),
                         "open parenthesis open parenthesis negative 2 minus 5 times negative 5 "
                         "close parenthesis plus 3 close parenthesis equals")
        with self.assertRaises(ValueError):
            say(queue.MULTI, "2 / 5 =")
        question = "Where?\nOptions:\n(A) red\n(B) blue\n(C) green"
        self.assertEqual(say(queue.TRACK, question),
                         "Where?\nOptions:\nOption A: red\nOption B: blue\nOption C: green")
        with self.assertRaises(ValueError):
            say(queue.TEMP, question)
        with self.assertRaises(ValueError):
            say("math500", "Diagram")

    def test_spoken_pipeline_resumes_and_never_passes_transcript(self):
        import io
        import wave
        import torch
        from v2 import kimi_spoken
        from v2.benchmarks.written import ARITHMETIC

        def pcm(ssml):
            buffer = io.BytesIO()
            with wave.open(buffer, "wb") as stream:
                stream.setparams((1, 2, 24000, 0, "NONE", ""))
                stream.writeframes(ssml.encode() * 2)
            return buffer.getvalue()

        bank = {"fit": {"question": "One & two?"}, "test": {"question": "Three?", "answer": "42"}}
        media = kimi_spoken.inputs("gsm8k", bank, ARITHMETIC, list(bank), self.styles)
        plan = dict(self.plan, bank=bank, **media)
        plan.pop("audio")
        write_json(self.run_dir / "plan.json", plan)
        self.assertEqual(len(plan["requests"]), 10)
        keys = {(r["question_id"], r["style"]): r["clip"] for r in plan["records"]}
        self.assertIn("One &amp; two?", plan["requests"][keys["fit", "neutral"]]["ssml"])
        self.assertIn('style="cheerful"', plan["requests"][keys["test", "happy"]]["ssml"])
        prompt = ARITHMETIC.replace("below", "in the audio")
        self.assertEqual({r["prompt"] for r in plan["records"]}, {prompt})
        calls, fits = [], []

        class Model:
            checkpoint = {"revision": "test"}
            settings = {"checkpoint": checkpoint}

            def generate(self, path, text):
                calls.append((path.stem, text))
                return dict(response="ok")

            def steer(self, *args):
                return nullcontext()

        def measure(name, model, paths, text, emotion, layer):
            fits.append((paths["neutral"].stem, paths[emotion].stem, text))
            return dict(delta=torch.ones(3584), step=1)

        with patch("v2.azure.synthesize", side_effect=pcm) as synth, \
                patch("v2.experiment.backend", return_value=Model()), \
                patch("v2.experiment.gpu", nullcontext), patch("v2.divergence.measure", measure):
            for _ in range(2):
                for s in queue.STYLES:
                    kimi_spoken.materialize(self.run_dir, plan, s)
                    queue.generate("gsm8k", plan, s)
            self.assertEqual(synth.call_count, 10)
        self.assertEqual(fits, [(keys["fit", "neutral"], keys["fit", s], prompt) for s in queue.STYLES])
        self.assertCountEqual(calls, [(keys["test", s], prompt) for s in self.styles]
                              + [(keys["test", "neutral"], prompt)] * 4)
        for arm, folder, style in queue.folders(self.run_dir):
            self.assertEqual(queue.answers(self.run_dir, plan, folder, style),
                             [{"question_id": "test", "response": "ok"}])
        wav = self.run_dir / "audio" / (keys["test", "neutral"] + ".wav")
        wav.write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "Audio differs"):
            kimi_spoken.materialize(self.run_dir, plan, "angry")

    def test_spoken_worker_prepares_audio_and_propagates_mode(self):
        with patch.object(queue, "SPOKEN", True), \
                patch.object(queue, "lock", return_value=nullcontext()), \
                patch.object(queue.kimi_spoken, "materialize") as make, \
                patch.object(queue.subprocess, "run") as run, patch.object(queue, "export"):
            queue.worker(["gsm8k"])
        self.assertEqual([call.args[2] for call in make.call_args_list], list(queue.STYLES))
        self.assertEqual(run.call_count, 8)
        for call in run.call_args_list:
            self.assertIn("--spoken", call.args[0])

    def test_spoken_preflight_requires_credentials_for_new_audio(self):
        with patch.dict("os.environ", {}, clear=True):
            plan = dict(benchmark="gsm8k", requests={"new": {"text": "question"}})
            with self.assertRaisesRegex(SystemExit, "AZURE_SPEECH"):
                queue.kimi_spoken.preflight(self.run_dir, plan)
