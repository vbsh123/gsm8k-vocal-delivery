"""CPU checks for the paper protocols. No downloads, synthesis or model weights."""
import json
import tempfile
import unittest
from contextlib import nullcontext
from itertools import product
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from v2 import divergence, experiment
from v2.benchmarks import gsm8k_full, math500, temporal_sequences
from v2.evaluation import evaluate
from v2.examples import canonical_split
from v2.transfer_means import changes, paired_mean_test
from v2.utils import ROOT, digest, write_json
from v2.workflow import main


class Block(torch.nn.Module):
    def forward(self, x):
        return (x,)


class Fits(unittest.TestCase):
    def test_diffa_noncommitted_proposals_and_replay(self):
        block = Block()
        select = lambda data, *args: data
        decoder = SimpleNamespace(get_transfer_index_dynamic=select)

        def generate(path, prompt):
            angry = path == "a"
            buf = torch.zeros(1, 4 + int(angry), dtype=torch.long)
            for step in range(2):
                eligible = buf == 0
                eligible[:, :-3] = False
                tokens = torch.ones_like(buf)
                chosen = torch.zeros_like(eligible)
                chosen[:, -2 if step or angry else -3] = True
                if angry:
                    tokens[:, 0] = 34  # Prefix differences must never trigger divergence.
                    if step:
                        tokens[:, -1] = 2
                states = torch.zeros(*buf.shape, 2)
                if angry:
                    states[0, -1] = torch.tensor([4., 6.])
                block(states)
                ids, mask = decoder.get_transfer_index_dynamic((tokens, chosen), 0, "", eligible, buf)
                buf[mask] = ids[mask]

        model = SimpleNamespace(budget=3, layers=[block], generate=generate)
        event = divergence.diffa_pair(model, decoder, {"neutral": "n", "angry": "a"}, "q", "angry", 0)
        self.assertEqual((event["step"], event["positions"], event["timing_changes"]), (2, [2], 1))
        self.assertEqual(event["delta"].tolist(), [4., 6.])
        self.assertIs(select, decoder.get_transfer_index_dynamic)
        self.assertFalse(block._forward_hooks)

    def test_kimi_replay_including_end_token(self):
        class Sampler:
            def sample_text_logits(self, logits):
                return logits

        model = SimpleNamespace(budget=4, layers=[Block()])
        def generate(path, prompt):
            donor = int(path == "a")
            for i, token in enumerate([2, 3, donor, 4][:model.budget]):
                model.layers[0](torch.tensor([[[8, 9], [i*donor, -donor]]]))
                Sampler().sample_text_logits(torch.tensor([token]))
                if token == 0:
                    break

        model.generate = generate
        paths = {"neutral": "n", "angry": "a"}
        event = divergence.kimi_pair(model, Sampler, paths, "q", "angry", 0)
        self.assertEqual(event["step"], 3)
        self.assertEqual(event["delta"].tolist(), [2., -1.])
        paths["angry"] = "n"
        self.assertIsNone(divergence.kimi_pair(model, Sampler, paths, "q", "angry", 0)["delta"])
        self.assertEqual(model.budget, 4)
        self.assertFalse(model.layers[0]._forward_hooks)


class PaperWorkflow(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def test_written_tasks(self):
        main("gsm8k_full", ["prepare", "--run", str(self.root), "--model", "diffa", "--placement", "flipped"])
        main("gsm8k_full", ["split", "--run", str(self.root)])
        plan = json.loads((self.root/"plan.json").read_text())
        fit, test = (plan["reasoning_split"][k] for k in ("collection_ids", "test_ids"))
        self.assertEqual((len(fit), len(test)), (659, 660))
        self.assertFalse(set(fit) & set(test))
        self.assertTrue(all("answer" not in plan["bank"][q] for q in fit))
        self.assertTrue(all("answer" in plan["bank"][q] for q in test))
        self.assertTrue(all(r["prompt"].startswith(gsm8k_full.INSTRUCTION+"\n\n") for r in plan["records"]))
        for module, marker in [(math500, "#### <answer>"), (temporal_sequences, "The answer is (<letter>).")]:
            prompt = module.prompts(dict(question="Example", answer="secret"))[""]
            self.assertIn(marker, prompt)
            self.assertTrue(prompt.endswith("\n\nExample"))
            self.assertNotIn("secret", prompt)

    def test_paper_split_kimi(self):
        ref = json.loads((ROOT/"configs/ifeval-spoken508-split.json").read_text())
        ids = set(ref["collection_ids"]+ref["test_ids"])
        plan = dict(model="kimi", placement="spoken", benchmark="ifeval", bank=dict.fromkeys(ids))
        canonical_split(self.root, plan, paper=True)
        split = json.loads((self.root/"split.json").read_text())
        self.assertEqual([len(split[k]) for k in ("collection_ids","dev_ids","test_ids")], [190,64,254])
        self.assertEqual(set(sum(split.values(), [])), ids)
        self.assertEqual(sorted(ref["test_ids"]), split["test_ids"])

    def test_fit_weighting_resume_and_composition(self):
        for name, expected in (("diffa", 3.), ("kimi", 8./3)):
            run = self.root/name
            records = [dict(question_id=q, order=o, style=s, prompt=q, clip=s)
                       for q,o,s in product("abcd", ["+", "-"], ["neutral", "angry", "sad"])]
            plan = dict(model=name, benchmark="pbif", styles=["neutral","angry","sad"],
                        bank=dict.fromkeys("abcd", {}), records=records)
            write_json(run/"plan.json", plan)
            observed = []
            model = SimpleNamespace(settings=dict(checkpoint="mock"), checkpoint="mock",
                                    generate=lambda *args: dict(response="ok"),
                                    steer=lambda l,v,s: observed.append(v*s) or nullcontext())

            deltas = iter([1.,3.,4.,None,None,None])
            def measure(*args):
                val = next(deltas)
                return dict(step=1 if val else None, delta=torch.tensor([val]) if val else None)

            def fit():
                return experiment.collect(run, plan, list("abc"), ["d"], "angry", 0, "answer",
                                          None, method="divergence")
            with (patch.object(experiment,"backend",return_value=model),
                  patch.object(experiment,"gpu",nullcontext),
                  patch.object(experiment,"clip_path",return_value=run/"plan.json"),
                  patch.object(divergence,"measure",side_effect=measure)):
                path = fit()
                self.assertEqual(fit(), path)
                vector = torch.load(path, weights_only=True)
                self.assertAlmostEqual(vector["direction"].item(), expected, places=6)
                self.assertEqual(vector["contributions"], 2 if name=="diffa" else 3)
                second = run/"vectors"/"sad-L0-answer-divergence"/"direction.pt"
                experiment.save_tensor(second,dict(vector, emotion="sad", direction=torch.tensor([5.])))
                for a,b in ((.5,.5),(-1.,1.)):
                    experiment.generate(run,plan,vector=path,strength=a,second_vector=second,second_strength=b)
                    self.assertAlmostEqual(observed[-1].item(), a*expected+5*b, places=5)
                experiment.generate(run,plan,vector=path,audio_style="sad")
                self.assertEqual(len(observed),6)
                experiment.save_tensor(second,dict(vector, layer=1))
                with self.assertRaisesRegex(ValueError,"same model"):
                    experiment.generate(run,plan,vector=path,second_vector=second)

    def test_transfer_excludes_shared_fitting_questions(self):
        source = {"bank": {"fit": {"question": "What is 2 + 2?"}}}
        vector = self.root / "source" / "direction.pt"
        experiment.save_tensor(vector, dict(
            method="divergence", model="diffa", checkpoint="mock", benchmark="gsm8k_full",
            fit_text_hashes=list(experiment._problem_hashes(source, ["fit"])),
            layer=31, group="answer", head=None, emotion="angry", direction=torch.ones(1),
        ))
        bank = {
            "repeat": {"question": "WHAT is 2+2? Let's think step by step."},
            "disjoint": {"question": "What is 2 + 3?"},
            "train": {"question": "What is 2 + 4?"},
        }
        records = [dict(question_id=q, order="", style="neutral", prompt=q, clip="n") for q in bank]
        plan = dict(model="diffa", benchmark="mathif", styles=["neutral"], records=records, bank=bank)
        write_json(self.root / "plan.json", plan)
        prompts = []
        model = SimpleNamespace(
            checkpoint="mock", settings={"checkpoint": "mock"},
            generate=lambda path, prompt: prompts.append(prompt) or {"response": "ok"},
            steer=lambda *args: nullcontext(),
        )
        with (patch.object(experiment, "backend", return_value=model),
              patch.object(experiment, "gpu", nullcontext),
              patch.object(experiment, "clip_path", return_value=self.root / "plan.json")):
            experiment.generate(self.root, plan, vector=vector, target_ids=["repeat", "disjoint"])
            with self.assertRaisesRegex(ValueError, "empty disjoint"):
                experiment.generate(self.root, plan, vector=vector, target_ids=["repeat"])
        self.assertEqual(prompts, ["disjoint"])
        receipt, = (self.root / "steered").glob("*/intervention.json")
        data = json.loads(receipt.read_text())
        self.assertEqual(data["excluded_overlap"], ["repeat"])
        self.assertEqual(data["target_ids"], ["disjoint"])

    def test_prompt_weighting(self):
        records = [dict(question_id=q,order="",style=s) for q,s in product("ab",("neutral","happy"))]
        plan = dict(benchmark="ifeval", records=records)
        write_json(self.root/"plan.json",plan)
        folder = self.root/"natural"
        for r in records:
            write_json(folder/"answers"/(experiment.row_id(r)+".json"),
                       dict(record=r,plan_sha256=digest(self.root/"plan.json"),response="x"))
        edited = self.root/"steered"/"happy_audio"
        write_json(edited/"intervention.json", dict(audio_style="happy", emotion="angry"))
        for r in records:
            if r["style"] == "happy":
                write_json(edited/"answers"/(experiment.row_id(r)+".json"),
                           dict(record=r,plan_sha256=digest(self.root/"plan.json"),response="y"))

        def scorer(cache, bank, rows):
            result = []
            for r in rows:
                passed = r["response"] == "y" or (r["style"] == "happy" and r["question_id"] == "b")
                flags = [passed] * (3 if r["question_id"] == "a" else 1)
                result.append(dict(loose_instructions=flags, loose_prompt=passed))
            return result

        evaluate(self.root,dict(plan,bank={}),None,scorer=scorer)
        events = json.loads((folder/"summary.json").read_text())
        entry, = [x for x in events if x["style"]=="happy" and x["metric"].endswith("_mean_per_prompt")]
        self.assertEqual(entry["rate"],.5)
        self.assertEqual(entry["vs_neutral"]["gain_pp"],50.)
        entries = json.loads((edited/"summary.json").read_text())
        tested = [x for x in entries if "rate" in x]
        self.assertEqual(len(tested), 2)
        for metric in tested:
            self.assertEqual(metric["matched_audio"], 2)
            self.assertEqual(metric["vs_neutral"]["gain_pp"], 100.)
            self.assertEqual(metric["vs_unsteered_audio"]["gain_pp"], 50.)


class TargetMeans(unittest.TestCase):
    def test_paired_flip(self):
        self.assertEqual(paired_mean_test([([1,1],1),([1],2)]),(75.,.25))
        self.assertEqual(paired_mean_test([([0,0],1),([0],2)]),(0.,1.))
        rows = [dict(question_id="a",order=o) for o in ("tau+1","tau-1")]
        x = dict(instructions=[True]*7)
        y = dict(instructions=[False]*7)
        data = dict(rows=rows,controls={"neutral":[x,y]})
        result = changes("pbif",data,[dict(record=rows[0],metrics=y),dict(record=rows[1],metrics=x)])
        self.assertEqual(result,([0],14))
