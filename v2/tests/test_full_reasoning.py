from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from v2 import full_reasoning as f
from v2.utils import atomic_bytes, digest, write_json, lock


class TestCompletion(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.job = ("kimi", "spoken", "gsm8k")
        self.enterContext(patch.multiple(f, OUT=self.root/"out", SPOKEN=self.root/"old"))
        self.enterContext(patch.dict(f.SIZES, gsm8k=1))
        self.src = f.source(*self.job)
        bank = {"a":{"question":"2+2?"}, "b":{"question":"3+3?"}, "c":{"question":"4+4?"}}
        fit, test = f.half_split(bank)
        for q in test:
            bank[q]["answer"] = "#### 4"
        media = f.kr.kimi_spoken.inputs("gsm8k", bank, "Solve the problem below.",
                                         fit+test, f.STYLES, raw=True)
        self.plan = dict(benchmark="gsm8k", model="kimi", styles=list(f.STYLES),
                         bank=bank, budget=512, seed=42, **media,
                         reasoning_split=dict(collection_ids=fit, test_ids=test))
        write_json(self.src/"plan.json", self.plan)
        for key in media["requests"]:
            path = self.src/"audio"/(key+".wav")
            atomic_bytes(path, key.encode())
            write_json(path.with_suffix(".json"),dict(clip_id=key,audio_sha256=digest(path)))

    def test_coverage(self):
        jobs = f.JOBS["kimi"] + f.JOBS["diffa"]
        self.assertEqual(len(set(jobs)), 13)
        with patch.dict(f.SIZES, gsm8k=659):
            self.assertEqual(sum(len(f.STYLES)*f.SIZES[t] for m,k,t in jobs), 16760)
        for model in ("diffa","kimi"):
            self.assertEqual({t for m,k,t in jobs if m==model and k=="spoken"},set(f.pair.BBH)|{"gsm8k"})
        self.assertEqual({t for m,k,t in jobs if k=="written"},set(f.kr.TASKS))

    def test_only_missing_fit_answers_and_safe_resume(self):
        model = SimpleNamespace(settings={"budget":512}, generate=Mock(return_value={"response":"4"}))
        with patch.object(f.experiment,"gpu",return_value=nullcontext()), \
             patch.object(f.experiment,"backend",return_value=model), patch.object(f.experiment,"collect") as fit:
            f.generate(*self.job)
            f.generate(*self.job)
            self.assertEqual(model.generate.call_count, 5)
            fit.assert_not_called()
            run = f.OUT.joinpath(*self.job)
            self.assertFalse((self.src/"natural").exists())
            files = list((run/"natural/answers").glob("*.json"))
            ids = {f.kr.read(p)["record"]["question_id"] for p in files}
            self.assertEqual(ids,set(self.plan["reasoning_split"]["collection_ids"]))
            files[0].unlink()
            f.generate(*self.job)
            self.assertEqual(model.generate.call_count, 6)
            row = f.kr.read(files[0])
            write_json(files[0],dict(row,intervention_sha256="wrong"))
            with self.assertRaises(ValueError):
                f.generate(*self.job)

    def test_no_legacy_spoken_text_or_duplicate_rows(self):
        key = self.plan["records"][0]["clip"]
        with patch.dict(self.plan["requests"][key],text="open parenthesis"):
            with self.assertRaises(ValueError):
                f.select(self.plan,*self.job)
        self.plan["records"][-1] = self.plan["records"][0]
        with self.assertRaises(ValueError):
            f.select(self.plan,*self.job)

    def test_reject_changed_fit(self):
        self.plan["reasoning_split"]["collection_ids"].clear()
        with self.assertRaises(ValueError):
            f.select(self.plan,*self.job)

    def test_source_wait_does_not_hold_gpu_slot(self):
        lease = self.root/"gpu"
        def waiting(delay):
            with lock(lease):
                raise TimeoutError()
        with patch.object(f.kr,"LEASE",lease),patch.object(f,"ROOT",self.root), \
             patch.dict(f.JOBS, kimi=[self.job]), patch.object(f.time,"sleep",side_effect=waiting), \
             patch.object(f,"child") as child, self.assertRaises(TimeoutError):
            f.worker("kimi")
        child.assert_not_called()

    def test_tracking_resume_retries_only_transient_errors(self):
        from v2.azure import TransientTTSError
        with patch.object(f.pair, "prepare_raw", side_effect=[TransientTTSError(), None]) as audio, \
             patch.object(f.time, "sleep") as sleep:
            f.recover_tracking_audio()
            self.assertEqual(audio.call_count, 2)
            sleep.assert_called_once_with(60)
        with patch.object(f.pair, "prepare_raw", side_effect=ValueError("bad hash")) as audio:
            with self.assertRaises(ValueError):
                f.recover_tracking_audio()
            audio.assert_called_once_with(f.kr.TRACK)

    def test_tracking_reuses_completed_model_and_waits_for_gpu_leases(self):
        lease = self.root/"lease"
        with patch.object(f.pair, "OUT", self.root), patch.object(f.kr, "LEASE", lease), \
             patch.object(f.pair.prior, "OUT", self.root/"prior"), \
             patch.object(f, "recover_tracking_audio"), patch.object(f,"archive"), \
             patch.object(f, "child"), patch.dict(f.JOBS,diffa=[("kimi","written",f.kr.TRACK)]):
            f.pair.result("diffa", f.kr.TRACK).touch()
            def check(*args):
                for path in (lease, f.pair.prior.OUT/"worker.lock"):
                    with self.assertRaises(BlockingIOError), lock(path):
                        self.fail("queue lock not held")
            with patch.object(f.pair,"child",side_effect=check) as child:
                f.worker("diffa", recover=True)
            self.assertEqual([c.args for c in child.call_args_list],
                             [(p,"kimi",f.kr.TRACK) for p in ("generate","score")])
