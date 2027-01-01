from contextlib import ExitStack, nullcontext, redirect_stdout
import io
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from v2 import kimi_ifeval_541 as job
from v2.utils import digest, lock, write_json


class FullIFEval(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        root = Path(stack.enter_context(TemporaryDirectory()))
        stack.enter_context(patch.multiple(job, OUT=root/"full", ARCHIVE=root/"full.tar.gz"))
        stack.enter_context(patch.object(job.prior, "OUT", root/"old"))
        stack.enter_context(patch.multiple(job.extra, OUT=root/"extra", ARCHIVE=root/"extra.tar.gz"))
        stack.enter_context(redirect_stdout(io.StringIO()))
        split = job.read(job.extra.SPLIT)
        fit, test = split["collection_ids"], split["test_ids"]
        self.extra = ["ifeval_" + i for i in (
            "3305 1481 1943 2380 3098 1999 2549 2216 1936 2063 2505 2713 1908 334 2943 1592 "
            "3063 1129 3371 2034 2485 136 2465 2683 1375 3345 1377 3335 374 1739 2859 1147 1627"
        ).split()]
        self.bank = {q: {} for q in fit + test + self.extra}
        self.spec = dict(fit=fit+self.extra[:16], test=test+self.extra[16:], refit254="old", model={})
        self.inputs = {(q,"","neutral"):dict(record=dict(question_id=q, style="neutral", order=""))
                       for q in fit}
        self.root = job.prior.OUT/"ifeval/angry"
        self.data = dict(protocol="old", ids=[job.row_id(a["record"]) for a in self.inputs.values()],
                         count=200, style="angry")

    def test_frozen_split_and_no_crossovers(self):
        fit, test = job.split_ids(self.bank, dict(fit=self.spec["fit"][:254], test=self.spec["test"][:254]))
        self.assertEqual((fit, test), (self.spec["fit"], self.spec["test"]))
        self.assertEqual((len(fit),len(test),len(set(fit+test))), (270,271,541))
        with self.assertRaises(ValueError):
            job.split_ids(self.bank, dict(fit=test[:254], test=fit[:254]))

    def test_resume_and_divergent_pair_weighting(self):
        total = torch.full((28,3584),400.,dtype=torch.float64)
        job.save_tensor(self.root/"partial.pt", dict(self.data, total=total))
        job.save_tensor(self.root/"vectors.pt", dict(self.data, vectors=(total/200).float()))
        def extend():
            return job.direction(None, None, "angry", self.spec, self.inputs, "new")
        with patch.object(job,"clip") as clip, patch.object(job.prior.sweep,"collect") as collect:
            collect.side_effect = [({}, None)]*2 + [({},torch.ones(28,3584))]*14
            vec = extend()
            self.assertTrue(torch.equal(vec,torch.full_like(vec,414/214)))
            self.assertTrue(torch.equal(extend(),vec))
            self.assertEqual(collect.call_count,16)
            self.assertEqual({c.args[0] for c in clip.call_args_list},set(self.extra[:16]))
            job.save_tensor(self.root/"partial.pt",dict(self.data,total=total+1))
            with self.assertRaisesRegex(ValueError,"Invalid 254"):
                extend()

    def test_fresh_neutral_four_edits_and_paired_scores(self):
        spec = dict(self.spec,test=self.spec["test"][:2])
        write_json(job.OUT/"protocol.json",spec)
        token = digest(job.OUT/"protocol.json")
        model = Mock(settings={},layers=[torch.nn.Linear(1,1)]*28)
        model.generate.return_value = {"response":"answer"}
        def fit(model,sampler,style,*args):
            job.save_tensor(job.OUT/style/"direction.pt", {"direction":torch.ones(1)})
            return torch.ones(1)
        with patch.dict(sys.modules,{"kimia_infer.utils.sampler":SimpleNamespace(KimiASampler=None)}), \
             patch.object(job,"prepare",return_value=(spec,{},token)), \
             patch.object(job.prior.sweep.fit,"Kimi",return_value=model), \
             patch.object(job,"direction",side_effect=fit),patch.object(job,"clip",return_value=("wav","text")) as src, \
             patch.object(job.prior.sweep,"intervention",side_effect=lambda *args:nullcontext()) as edit, \
             patch.object(job.subprocess,"run"):
            job.generate()
            job.generate()
            self.assertEqual(model.generate.call_count,10)
            self.assertEqual(edit.call_count,8)
            self.assertTrue(all(c.args[1]==("all",22,1) for c in edit.call_args_list))
            self.assertTrue(all(c.args[1]=="neutral" for c in src.call_args_list))
        flags = [[False],[True,False],[True],[True,False]]
        data = [{m: x if m.endswith("instructions") else all(x) for m in job.METRICS} for x in flags]
        with patch.object(job.ifeval,"examples",return_value={}), patch.object(job.ifeval,"score",return_value=data):
            job.score("angry")
            results = job.read(job.OUT/"angry/paired.json")["results"]
            self.assertEqual(results["strict_instructions"]["instructions"],3)
            self.assertEqual(results["strict_prompt"]["wins"],1)
            write_json(job.answer_path("angry",spec["test"][0]), dict(question_id="wrong"))
            with self.assertRaisesRegex(ValueError,"Stale answer"):
                job.score("angry")

    def test_repeated_start(self):
        with lock(job.OUT/"worker.lock"), patch.object(job.subprocess,"Popen") as launch:
            job.start()
            launch.assert_not_called()
