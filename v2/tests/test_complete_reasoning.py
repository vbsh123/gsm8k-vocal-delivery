import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from v2 import complete_reasoning as queue


class FollowupTest(unittest.TestCase):
    def test_queue_coverage(self):
        arms = [(task, arm) for task in queue.PLANS for arm in queue.jobs(task)]
        self.assertEqual(len(set(arms)), 27)
        self.assertFalse(any("angry" in arm for _, arm in arms))
        self.assertEqual(list(queue.jobs("gsm8k")), ["natural-happy", "natural-sad", "natural-terrified"])
        for t in (queue.TRACK, queue.TEMP, queue.MULTI, "math500"):
            self.assertEqual(len(list(queue.jobs(t))), 6)

    def test_wrong_prompt_or_receipt_fails(self):
        with self.assertRaises(ValueError):
            queue.verify("gsm8k", {"instruction": "short prompt"})
        record = dict(question_id="q", style="neutral", prompt="Q")
        row = dict(record=record, protocol="p", vector=None, response="A")
        queue.validate_answers([row], [record], "neutral", "p", None)
        for bad in ([], [dict(row, protocol="bad")], [dict(row, vector="bad")],
                    [dict(row, record=dict(record, prompt="changed"))]):
            with self.assertRaises(ValueError):
                queue.validate_answers(bad, [record], "neutral", "p", None)

    def test_math500_never_uses_legacy_metrics(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(queue, "grade") as grade:
            run = SimpleNamespace(root=Path(directory), task="math500")
            row = {"response": "full text"}
            queue.save(run, [], "natural-happy", [row])
            grade.assert_not_called()
            self.assertEqual(json.loads((run.root / "natural-happy/rows.jsonl").read_text()), row)

    def test_partial_audio_resume(self):
        import diffa_reasoning_divergence as original

        class Run(original.Run):
            def treatment(self, arm):
                return "happy", None

            @property
            def root(self):
                return Path(directory)

        with tempfile.TemporaryDirectory() as directory:
            plan = dict(instruction="Solve", test_ids=["a", "b"], bank={
                "a": dict(question="1"), "b": dict(question="2")})
            run = Run("gsm8k", plan, {"happy": "happy.wav"})
            queue.write_json(run.root / "plan.json", plan)
            queue.write_json(run.root / "audio.json", {})
            generated = []

            def generate(path, prompt):
                generated.append((path, prompt))
                return {"response": prompt}

            model = SimpleNamespace(generate=generate)
            arm = "natural-happy"
            self.assertEqual(queue.answers(run, arm, None, None), [])
            first = queue.answers(run, arm, model, None)
            next((run.root / arm / "answers").glob("*.json")).unlink()
            self.assertEqual(len(queue.answers(run, arm, None, None)), 1)
            self.assertEqual(queue.answers(run, arm, model, None), first)
            self.assertEqual(len(generated), 3)
