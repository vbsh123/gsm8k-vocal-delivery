"""CPU checks for the paper protocols. No downloads, synthesis or model weights."""
import json
import tempfile
import unittest
from contextlib import nullcontext
from itertools import product
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from v2 import divergence, experiment
from v2.benchmarks import gsm8k_full, math500, temporal_sequences
from v2.evaluation import evaluate, paired_instructions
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

    def test_math500_uses_original_solution_and_complete_response(self):
        raw = [dict(problem="Q0", solution="derivation zero"),
               dict(problem="Q1", solution="derivation one")]
        docs = [dict(doc, answer="harness reference") for doc in reversed(raw)]
        task = Mock()
        task.process_docs.return_value = docs
        task.process_results.side_effect = [dict(math_verify=1, exact_match=0),
                                            dict(math_verify=0, exact_match=1)]
        modules = {"datasets": SimpleNamespace(Dataset=SimpleNamespace(from_list=list)),
                   "lm_eval.tasks.minerva_math": SimpleNamespace(utils=task)}
        bank = {f"math500_{i:04d}": dict(question=doc["problem"]) for i, doc in enumerate(raw)}
        rows = [dict(question_id="math500_0001", response="  calculation\n#### 7\n"),
                dict(question_id="math500_0000", response="no marker")]
        with (patch.dict("sys.modules", modules),
              patch.object(math500, "version", return_value="0.8.0"),
              patch.object(math500, "_release", return_value=raw)):
            self.assertEqual(math500.score(self.root, bank, rows),
                             [{"math_verify": True}, {"math_verify": False}])
            task.process_docs.assert_called_once_with(raw[::-1])
            self.assertEqual([c.args for c in task.process_results.call_args_list],
                             [(doc, [row["response"]]) for doc, row in zip(docs, rows)])
            bank["math500_0001"]["question"] = "unrelated"
            with self.assertRaisesRegex(ValueError, "reference mismatch"):
                math500.score(self.root, bank, rows)

    def test_kimi_refit_and_original_sweep(self):
        ref = json.loads((ROOT/"configs/ifeval-spoken508-split.json").read_text())
        ids = set(ref["collection_ids"]+ref["test_ids"])
        plan = dict(model="kimi", placement="spoken", benchmark="ifeval", bank=dict.fromkeys(ids))
        canonical_split(self.root / "refit", plan)
        refit = json.loads((self.root / "refit/split.json").read_text())
        self.assertEqual(refit["collection_ids"], ref["collection_ids"])
        self.assertEqual(refit["test_ids"], ref["test_ids"])
        self.assertEqual(len(set(refit["collection_ids"])), 254)
        self.assertEqual(len(set(refit["test_ids"])), 254)
        self.assertFalse(set(refit["collection_ids"]) & set(refit["test_ids"]))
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

            width = 4096 if name == "diffa" else 3584
            deltas = iter([1.,3.,4.,None,None,None])
            def measure(*args):
                val = next(deltas)
                return dict(step=1 if val else None, delta=torch.full((width,), val) if val else None)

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
                self.assertAlmostEqual(vector["direction"][0].item(), expected, places=6)
                self.assertEqual(vector["contributions"], 2 if name=="diffa" else 3)
                second = run/"vectors"/"sad-L0-answer-divergence"/"direction.pt"
                experiment.save_tensor(second,dict(vector, emotion="sad", direction=torch.full((width,), 5.)))
                for a,b in ((.5,.5),(-1.,1.)):
                    experiment.generate(run,plan,vector=path,strength=a,second_vector=second,second_strength=b)
                    self.assertAlmostEqual(observed[-1][0].item(), a*expected+5*b, places=5)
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
            layer=31, group="answer", head=None, emotion="angry", direction=torch.ones(4096),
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

    def test_pooled_instruction_weighting(self):
        records = [dict(question_id=q,order="",style=s,clip="sample") for q,s in product("ab",("neutral","happy"))]
        audio = self.root/"audio/sample.wav"
        audio.parent.mkdir()
        audio.write_bytes(b"recording")
        write_json(audio.with_suffix(".json"), dict(clip_id="sample",audio_sha256=digest(audio)))
        plan = dict(benchmark="ifeval", records=records, styles=["neutral","happy"])
        write_json(self.root/"plan.json",plan)
        folder = self.root/"natural"
        for r in records:
            write_json(folder/"answers"/(experiment.row_id(r)+".json"),
                       dict(record=r,plan_sha256=digest(self.root/"plan.json"),audio_sha256=digest(audio),response="x"))
        edited = self.root/"steered"/"happy_audio"
        write_json(edited/"intervention.json", dict(audio_style="happy", emotion="angry", target_ids=["a","b"]))
        for r in records:
            if r["style"] == "happy":
                write_json(edited/"answers"/(experiment.row_id(r)+".json"),
                           dict(record=r,plan_sha256=digest(self.root/"plan.json"),audio_sha256=digest(audio),
                                intervention_sha256=digest(edited/"intervention.json"),response="y"))

        def scorer(cache, bank, rows):
            result = []
            for r in rows:
                passed = r["response"] == "y" or (r["style"] == "happy" and r["question_id"] == "b")
                flags = [passed] * (3 if r["question_id"] == "a" else 1)
                result.append(dict(loose_instructions=flags, loose_prompt=passed))
            return result

        evaluate(self.root,dict(plan,bank={}),None,scorer=scorer)
        events = json.loads((folder/"summary.json").read_text())
        entry, = [x for x in events if x["style"]=="happy" and x["metric"]=="loose_instructions"]
        self.assertEqual((entry["passed"], entry["total"], entry["rate"]), (1, 4, .25))
        self.assertEqual(entry["vs_neutral"]["gain_pp"], 25.)
        entries = json.loads((edited/"summary.json").read_text())
        self.assertEqual(len(entries), 2)
        for metric in entries:
            self.assertEqual(metric["matched_audio"], 2)
            self.assertEqual(metric["vs_neutral"]["gain_pp"], 100.)
            gain = 75. if metric["metric"] == "loose_instructions" else 50.
            self.assertEqual(metric["vs_unsteered_audio"]["gain_pp"], gain)

    def test_swap_whole_prompts(self):
        comparison = paired_instructions([([0,0,0], [1,1,1]), ([0], [1])])
        self.assertEqual(comparison["paired_swap_p"], .5)
        self.assertEqual(comparison["instructions"], 4)
        self.assertEqual(comparison["pairs"], 2)
        self.assertEqual(paired_instructions([([0], [0])])["paired_swap_p"], 1.)
        for bad in ([], [([], [])], [([0,1], [0])]):
            with self.assertRaises(ValueError):
                paired_instructions(bad)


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
