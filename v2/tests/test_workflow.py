"""CPU regression checks for the unified runner and native hook positions."""

import io
import json
import tempfile
import unittest
import wave
from contextlib import contextmanager, nullcontext
from pathlib import Path
from unittest.mock import patch

import torch

from v2 import experiment
from v2.diffa import Diffa
from v2.examples import split_ids
from v2.kimi import Kimi
from v2.workflow import main


class WorkflowTests(unittest.TestCase):
    def test_full_pipeline_resume_and_reference_separation(self):
        def wav():
            buffer = io.BytesIO()
            with wave.open(buffer, "wb") as f:
                f.setparams((1, 2, 24000, 0, "NONE", ""))
                f.writeframes(bytes(4800))
            return buffer.getvalue()

        class Model:
            def __init__(self):
                self.checkpoint = {"weights": "test"}
                self.settings = {"model": "test", "checkpoint": self.checkpoint}
                self.traces = None
                self.shift = 0
                self.inputs = []

            def generate(self, path, prompt):
                self.inputs.append((path, prompt))
                if self.traces is not None:
                    self.traces.append(torch.tensor([len(self.inputs)], dtype=torch.float))
                return dict(response=f"#### {120 + self.shift}", response_tokens=3)

            @contextmanager
            def capture(self, layer):
                self.traces = []
                try:
                    yield self.traces
                finally:
                    self.traces = None

            difference = staticmethod(Diffa.difference)

            @contextmanager
            def steer(self, layer, direction, strength):
                self.shift = int(direction.item() * strength)
                try:
                    yield
                finally:
                    self.shift = 0

        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)

            def stage(name, *options):
                return main("gsm8k", [name, "--run", str(run), *options])

            stage("prepare", "--model", "diffa", "--placement", "flipped", "--limit", "2")
            plan = json.loads((run / "plan.json").read_text())
            self.assertEqual(len(plan["records"]), 4)
            self.assertEqual(len(plan["requests"]), 2)
            self.assertTrue(all("prosody" not in v["ssml"] for v in plan["requests"].values()))
            self.assertEqual(
                set(r["prompt"] for r in plan["records"]),
                {item["question"] for item in plan["bank"].values()},
            )
            source = run / "original"
            source.mkdir()
            manifest = source / "plan.jsonl"
            requests = list(plan["requests"].values())
            (source / "test.wav").write_bytes(wav())
            manifest.write_text(
                "".join(
                    json.dumps(
                        dict(
                            provider="azure",
                            request=r["ssml"],
                            question_id="carrier",
                            audio_path="test.wav",
                        )
                    )
                    + "\n"
                    for r in requests
                )
            )
            stage("audio", "--manifest", str(manifest))
            with (
                patch("v2.classify.load_predictor", return_value=object()),
                patch("v2.classify.classify_file", return_value={"emotion": "neutral"}),
            ):
                stage("classify", "--device", "cpu")
            fit, test = list(plan["bank"])
            split = run / "split.json"
            split.write_text(json.dumps(dict(collection_ids=[fit], test_ids=[test])))
            model = Model()
            with (
                patch.object(experiment, "backend", return_value=model),
                patch.object(experiment, "gpu", nullcontext),
            ):
                stage("generate")
                vector = stage("collect", "--emotion", "angry", "--split", str(split), "--layer", "31")
                stage("steer", "--vector", str(vector))
                n = len(model.inputs)
                stage("generate")
                stage("collect", "--emotion", "angry", "--split", str(split), "--layer", "31")
                stage("steer", "--vector", str(vector))
                self.assertEqual(n, 7)
                self.assertEqual(len(model.inputs), n)
                with tempfile.TemporaryDirectory() as other:
                    target = Path(other)

                    def multiarith(action, *options):
                        return main("multiarith", [action, "--run", other, *options])

                    multiarith("prepare", "--model", "diffa", "--placement", "flipped", "--limit", "2")
                    multiarith("audio", "--manifest", str(manifest))
                    target_fit, target_test = json.loads((target / "plan.json").read_text())["bank"]
                    target_split = target / "split.json"
                    target_split.write_text(
                        json.dumps(dict(collection_ids=[target_fit], test_ids=[target_test]))
                    )
                    with self.assertRaisesRegex(ValueError, "transfer-split"):
                        multiarith("steer", "--vector", str(vector))
                    multiarith("steer", "--vector", str(vector), "--transfer-split", str(target_split))
                    result = json.loads(next((target / "steered").glob("*/answers/*.json")).read_text())
                    self.assertEqual(result["record"]["question_id"], target_test)

            stage("score")
            summary = json.loads(next((run / "steered").glob("*/summary.json")).read_text())
            self.assertTrue(all(row["matched"] == 1 for row in summary))
            scores = (run / "natural/scores.jsonl").read_text().splitlines()
            self.assertEqual(len(scores), 4)
            with self.assertRaises(ValueError):
                stage("prepare", "--model", "kimi", "--placement", "flipped", "--limit", "2")
            next((run / "audio").glob("*.wav")).write_bytes(b"bad audio")
            with self.assertRaises(ValueError):
                stage("generate")

    def test_ready_instruction_scoring(self):
        from v2.benchmarks.multiarith import ready_checks

        self.assertTrue(ready_checks("  READY!  ")["ready-only"])
        self.assertFalse(ready_checks("Already done")["ready-opening"])
        self.assertFalse(ready_checks("Ready.\n#### 2 + 2")["written-operation"])
        self.assertFalse(ready_checks("Ready.\n#### 4 units")["exact-final-line"])
        # The instruction checker detects a written operation even when the answer is wrong.
        self.assertTrue(ready_checks("Ready. 2 × 2 = 8\n#### 8")["all-three-observed"])

    def test_mathif_repeated_questions_cannot_leak(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "split.json"
            path.write_text('{"collection_ids":["1"],"test_ids":["2"]}')
            with self.assertRaisesRegex(ValueError, "repeated"):
                split_ids(
                    path, {"1": {"question": "how many?"}, "2": {"question": "how  many?"}}, "mathif"
                )

    def test_native_hook_scopes(self):
        class Block(torch.nn.Module):
            def forward(self, hidden):
                return (hidden,)

        hidden = torch.arange(12.0).reshape(1, 6, 2)
        block = Block()
        diffa = Diffa.__new__(Diffa)
        diffa.layers, diffa.budget, diffa.group = [block], 4, "answer"
        with diffa.capture(0) as trace:
            self.assertTrue(torch.equal(block(hidden)[0], hidden))
        torch.testing.assert_close(trace[0], hidden[0, -4:].mean(0))
        with diffa.steer(0, torch.ones(2), 1):
            result = block(hidden)[0]
        torch.testing.assert_close(result[:, :-4], hidden[:, :-4])
        torch.testing.assert_close(result[:, -4:], hidden[:, -4:] + 1)

        class Native(torch.nn.Module):
            def forward(self, x, is_continuous_mask=None):
                return block(x)[0]

        kimi = Kimi.__new__(Kimi)
        kimi.model = type("Wrapper", (), {"alm": Native()})()
        kimi.layers, kimi.group, kimi.audio_state, kimi.schedule = [block], "audio", {}, "all"
        mask = torch.tensor([[False, True, True, False, False, False]])
        with kimi.capture(0) as trace:
            kimi.model.alm.forward(hidden, is_continuous_mask=mask)
            kimi.model.alm.forward(hidden[:, -1:])
        self.assertEqual(len(trace), 1)
        torch.testing.assert_close(trace[0], hidden[0, 1:3].mean(0))
        with kimi.steer(0, torch.ones(2), 1):
            result = kimi.model.alm.forward(hidden, is_continuous_mask=mask)
            step = kimi.model.alm.forward(hidden[:, -1:])
        torch.testing.assert_close(result[mask], hidden[mask] + 1)
        torch.testing.assert_close(step, hidden[:, -1:])
        self.assertFalse(block._forward_hooks)
