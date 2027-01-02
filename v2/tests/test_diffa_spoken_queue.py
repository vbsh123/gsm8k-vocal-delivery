import io
import json
import subprocess
import tarfile
import unittest
from contextlib import nullcontext, redirect_stdout
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from v2 import diffa_spoken_inputs as media, diffa_spoken_queue as job
from v2.utils import lock, write_json


class SpokenQueue(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())) / "repo"
        self.out = self.root / "outputs/diffa-spoken-L31"
        self.out.mkdir(parents=True)
        self.enterContext(patch.multiple(job, ROOT=self.root, OUT=self.out, LOG=self.out / "run.log"))
        self.enterContext(patch.multiple(media, BASE=self.out, RAM=self.root.parent / "ram"))
        self.log = self.enterContext(redirect_stdout(io.StringIO()))

    def test_original_split_and_style_coverage(self):
        self.assertEqual(job.TASKS[:3], ("mathif", "ifeval", "pbif"))
        self.assertNotIn("math500", job.TASKS)
        for task, n, orders in [("mathif", 210, [""]), ("pbif", 99, ["+1", "-1"])]:
            plan = media.if_plan(task, media.source(task)["bank"], orders)
            split = plan["reasoning_split"]
            fit, test = split["collection_ids"], split["test_ids"]
            self.assertEqual((len(fit), len(test)), (n, n))
            self.assertFalse(set(fit) & set(test))
            self.assertEqual(len({r["clip"] for r in plan["records"]}), n*2*5*len(orders))
            self.assertEqual({r["prompt"] for r in plan["records"]}, {"Follow the instructions in the audio."})
            self.assertEqual((plan["layer"], plan["budget"], plan["seed"]), (31, 1024, 42))

    def test_pack_verified_wavs_and_restore_to_ram(self):
        self.enterContext(patch.object(media, "ROOT", self.root))
        media.RAM.mkdir()
        run = self.root / "outputs/v2/kimi-spoken-2048/mathif"
        (run / "audio").mkdir(parents=True)
        records, index = [], []
        for i in range(420):
            for style in media.STYLES[2:]:
                key = str(i) + style
                records.append(dict(question_id=str(i), style=style, clip=key))
                (run / "audio" / (key + ".wav")).write_bytes(key.encode())
                index.append([str(i), style, sha256(key.encode()).hexdigest()])
        write_json(run / "plan.json", dict(records=records))
        with self.assertRaisesRegex(ValueError, "1260"):
            media.pack()
        self.enterContext(patch.object(media, "EXTRA", sha256(json.dumps(sorted(index)).encode()).hexdigest()))
        media.pack()
        with self.assertRaises(FileExistsError):
            media.pack()
        self.enterContext(patch.object(media, "source", return_value={"clips": []}))
        media.math_audio(dict(records=records), extra=True)
        folder = self.out / "mathif/audio"
        self.assertTrue(folder.is_symlink())
        self.assertEqual((folder / "1happy.wav").read_bytes(), b"1happy")
        (folder / "1happy.wav").write_bytes(b"modified")
        with self.assertRaisesRegex(ValueError, "1260"):
            media.math_audio(dict(records=records), extra=True)

    def test_original_mathif_audio_directory_archive(self):
        media.RAM.mkdir()
        q = "aime_double/aime-double-0"
        bank = {q: media.source("mathif")["bank"][q]}
        key = "a0f53529200187b6fb136e58ba71c96bd398bbfefb0d1ba3f90aa8b7f7c370ae"
        self.assertEqual(media.math_clip_ids(bank, ["happy"]), {key: (q, "happy")})
        plan = dict(bank=bank, records=[dict(question_id=q, style="happy", clip="target")])
        data = b"original audio"
        path = self.root/"source.wav"
        path.write_bytes(data)
        with tarfile.open(media.RAM/media.MORE, "w:gz") as tar:
            tar.add(path, arcname="audio/" + key + ".wav")
            tar.add(path, arcname="audio/" + key + ".json")
        with patch.object(media, "check_extra") as verify:
            media.math_audio(plan, extra=True)
            verify.assert_called_once_with([[q, "happy", sha256(data).hexdigest()]])
        self.assertEqual((self.out/"mathif/audio/target.wav").read_bytes(), data)
        with self.assertRaisesRegex(ValueError, "1260"):
            media.math_audio(plan, extra=True)

    def test_generate_wait_resume_score_and_verify(self):
        import torch
        run = self.out / "mathif"
        fit, test = ["fit"], ["one", "two"]
        records = [dict(question_id=q, style=s, clip=s, order="", prompt=q)
                   for q in fit + test for s in media.STYLES]
        plan = dict(benchmark="mathif", budget=1024, model="diffa", styles=media.STYLES,
                    bank={q: dict(question=q) for q in fit + test}, records=records,
                    reasoning_split=dict(collection_ids=fit, test_ids=test), full_delivery=True)
        write_json(run / "plan.json", plan)
        self.enterContext(patch.object(media, "prepare_math", return_value=plan))
        self.enterContext(patch.object(media, "math_audio", side_effect=[media.MissingAudio(), None, None]))
        self.enterContext(patch.object(job.time, "sleep"))
        for s in media.STYLES:
            media.store(run / "audio", s, s.encode())

        class Fake:
            settings = {"checkpoint": "fake"}
            checkpoint = "fake"
            calls = []

            def generate(self, path, prompt):
                self.calls.append((path.stem, prompt))
                return dict(response=prompt)

            def steer(self, layer, direction, strength):
                assert (layer, strength) == (31, 1)
                return nullcontext()

        self.enterContext(patch.object(job.experiment, "gpu", nullcontext))
        self.enterContext(patch.object(job.experiment, "backend", return_value=Fake()))
        self.enterContext(patch.object(job.gc, "collect"))
        measure = self.enterContext(patch("v2.divergence.measure",
                                          side_effect=lambda *args: dict(delta=torch.ones(4096))))
        job.generate("mathif")
        self.assertIn("Waiting for the remaining", self.log.getvalue())
        self.assertEqual(Fake.calls[:6], [(s, q) for q in fit + test for s in ("neutral", "angry")])
        self.assertEqual(Fake.calls[15:], [("neutral", q) for q in test] * 4)
        self.assertEqual([c.args[3:] for c in measure.call_args_list], [("fit", s, 31) for s in job.STYLES])
        with tarfile.open(self.root.parent / "diffa-spoken-mathif-delivery.tar.gz") as tar:
            self.assertEqual(sum("natural/answers/" in k for k in tar.getnames()), 15)
        next((run / "steered").glob("*/answers/*.json")).unlink()
        job.generate("mathif")
        self.assertEqual((len(Fake.calls), measure.call_count), (24, 4))
        def checker(cache, bank, rows):
            return [dict(hard=r["response"] == "fit") for r in rows]
        with patch.object(media.mathif, "score", side_effect=checker):
            job.score("mathif")
        job.summary(["mathif"])
        self.assertIn("N=2 0.00% +0.00 pp p=1", self.log.getvalue())
        with tarfile.open(job.result("mathif")) as tar:
            self.assertEqual(len(tar.extractfile("natural/scores.jsonl").readlines()), 15)
            self.assertEqual(sum(n.endswith("scores.jsonl") for n in tar.getnames()), 5)
        path = next((run / "steered").glob("*/intervention.json"))
        write_json(path, dict(job.read(path), target_ids=fit))
        with self.assertRaisesRegex(ValueError, "intervention"):
            job.score("mathif")

    def test_no_double_start_or_missing_archive(self):
        with patch.object(job.subprocess, "Popen") as start, patch.object(media, "ROOT", self.root):
            with self.assertRaises(media.MissingAudio):
                job.launch(["mathif"])
            with lock(self.out / "worker.lock"):
                job.launch(["ifeval"])
            start.assert_not_called()
            job.launch(["ifeval"])
            self.assertEqual(start.call_args.args[0][-2:], ["worker", "ifeval"])
            self.assertEqual(len(start.call_args.kwargs["pass_fds"]), 1)

    def test_delegate_only_unstarted_and_continue_after_failed_grading(self):
        self.enterContext(patch.object(job.resource, "setrlimit"))
        job.delegate(["gsm8k"])
        (self.out / "current").write_text("mathif")
        with self.assertRaises(ValueError):
            job.delegate(["mathif"])
        results = [subprocess.CompletedProcess([], code) for code in (0, -11, 0, 0)]
        with patch.object(job.subprocess, "run", side_effect=results) as child:
            with self.assertRaisesRegex(SystemExit, "mathif"):
                job.worker(["mathif", "gsm8k", "ifeval"])
        self.assertEqual([c.args[0][-2:] for c in child.call_args_list],
                         [[op, task] for task in ["mathif", "ifeval"] for op in ["generate", "score"]])
        self.assertEqual((self.out / "current").read_text(), "")


if __name__ == "__main__":
    unittest.main()
