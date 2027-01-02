import hashlib
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from v2 import diffa_resume as r
from v2.utils import lock


class Recovery(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.root = root
        self.enterContext(patch.multiple(r, RAM=root, ROOT=root/"repo", LOG=root/"resume.log"))
        self.enterContext(patch.multiple(r.pair, OUT=root/"pair", GRADE=root/"grade", KIMI=root/"kimi"))
        self.enterContext(patch.multiple(r.full, OUT=r.pair.OUT/"reasoning-extra-delivery"))
        self.enterContext(patch.multiple(r.pair.prior, OUT=root/"prior", ROOT=root/"repo"))
        self.enterContext(patch.multiple(r.full.kr, LEASE=root/"lease", BUNDLE=root/"transfer.zip"))
        self.enterContext(patch.dict(os.environ))
        self.enterContext(patch.object(r.resource,"setrlimit"))
        (root/"incoming").mkdir()
        for p in [r.pair.GRADE,r.pair.KIMI,r.full.kr.BUNDLE,r.pair.prior.OUT/"pbif/plan.json"]:
            p.parent.mkdir(parents=True,exist_ok=True)
            p.touch()
        r.pair.OUT.mkdir()

    def test_rejects_partial_and_wrong_hash_without_replacing_files(self):
        self.enterContext(patch.dict(r.FILES,{r.GSM:(4,hashlib.sha256(b"good").hexdigest())},clear=True))
        partial = self.root/r.GSM
        partial.write_bytes(b"a")
        incoming = self.root/"incoming"/r.GSM
        incoming.write_bytes(b"oops")
        self.assertEqual(r.uploads(),{})
        incoming.write_bytes(b"good")
        paths=r.uploads()
        self.assertEqual(paths,{r.GSM:str(incoming)})
        with patch.object(r.pair,"child") as child:
            r.run_pair("diffa","gsm8k",paths)
            self.assertEqual([c.args[0] for c in child.call_args_list],["import","generate","score"])
        self.assertEqual(r.pair.media.archive(r.pair.gsm_archive()),incoming)
        self.assertEqual(partial.read_bytes(),b"a")

    def test_safe_launch_and_duplicate_guard(self):
        os.environ["AZURE_SPEECH_KEY"]="dummy"
        with patch.object(r.shutil,"disk_usage",return_value=type("Disk",(),{"free":100*1024**3})), \
             patch.object(r.subprocess,"Popen") as launch:
            with lock(r.pair.OUT/"resume.lock"):
                r.start()
                launch.assert_not_called()
            r.start()
            env=launch.call_args.kwargs["env"]
            self.assertNotIn("AZURE_SPEECH_KEY",env)
            self.assertEqual(env["DIFFA_EXTRA_IN_RAM"],"1")
            self.assertEqual(Path(env["TMPDIR"]),r.pair.OUT/"tmp")
            self.assertTrue(launch.call_args.kwargs["pass_fds"])

    def test_preserves_partial_work_checks_locks_and_skips_finished_pbif(self):
        prior=r.pair.prior
        (prior.OUT/"pbif/natural").mkdir()
        (prior.OUT/"pbif/natural/summary.json").write_text("[]")
        prior.result("pbif").touch()
        job=r.full.JOBS["diffa"][0]
        old=r.ROOT/"outputs/reasoning-extra-delivery"
        src=old.joinpath(*job)
        src.mkdir(parents=True)
        (src/"plan.json").write_text("saved")
        def resumed(pbif_failed=False):
            self.assertFalse(pbif_failed)
            for p in (r.pair.OUT/"worker.lock",old/"worker.lock"):
                with self.assertRaises(BlockingIOError),lock(p):
                    self.fail("queue not locked")
            self.assertEqual((r.full.OUT.joinpath(*job)/"plan.json").read_text(),"saved")
        with patch.object(r,"schedule",side_effect=resumed),patch.object(prior,"worker") as pbif:
            r.worker()
            pbif.assert_not_called()
            prior.result("pbif").unlink()
            r.worker()
            pbif.assert_called_once_with(["pbif"])
        self.assertEqual((src/"plan.json").read_text(),"saved")

    def test_waiting_upload_does_not_block_ready_work(self):
        for m in r.pair.LAYERS:
            for t in r.pair.BBH:
                r.pair.result(m,t).touch()
        seen=[]
        def run(m,task,paths):
            for p in (r.full.kr.LEASE,r.pair.prior.OUT/"worker.lock"):
                with self.assertRaises(BlockingIOError),lock(p):
                    self.fail("GPU not locked")
            seen.append(task)
            r.pair.result(m,task).touch()
        def pause(_):
            with lock(r.full.kr.LEASE),lock(r.pair.prior.OUT/"worker.lock"):
                seen.append("waiting")
        paths={n:n for n in r.INPUTS["mathif"]}
        with patch.object(r,"uploads",side_effect=[paths,paths,{},r.FILES]), \
             patch.object(r,"run_pair",side_effect=run),patch.object(r.time,"sleep",side_effect=pause), \
             patch.dict(r.full.JOBS,diffa=[("diffa","spoken",r.pair.BBH[0]),("diffa","spoken","gsm8k")]), \
             patch.object(r,"extra",side_effect=lambda j:seen.append("extra "+j[2])):
            r.schedule()
        self.assertEqual(seen,["mathif","extra bbh_multistep","waiting","gsm8k","extra gsm8k"])
        self.assertTrue((r.pair.OUT/"reasoning-extra-diffa.tar.gz").exists())

    def test_failed_task_does_not_starve_others(self):
        for m in r.pair.LAYERS:
            for t in r.pair.BBH:
                r.pair.result(m,t).touch()
        with patch.object(r,"uploads",return_value=r.FILES),patch.dict(r.full.JOBS,diffa=[]), \
             patch.object(r,"run_pair",side_effect=[subprocess.CalledProcessError(1,[]),None]) as job:
            with self.assertRaisesRegex(SystemExit,"mathif"):
                r.schedule()
        self.assertEqual([x.args[1] for x in job.call_args_list],["mathif","gsm8k"])
