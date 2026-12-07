import json
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import qwen_ifeval as pilot
from v2.utils import digest, write_json


class QwenIFEvalTests(unittest.TestCase):
    def test_fixed_cohort_and_modality_placement(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            pilot.prepare(out)
            ids = json.loads((out / "questions.json").read_text())
            self.assertEqual(len(set(ids)), 200)
            for placement, clips in (("spoken", 1000), ("flipped", 5)):
                plan = json.loads((out / placement / "plan.json").read_text())
                self.assertEqual(plan["budget"], 1024)
                self.assertEqual(len(plan["requests"]), clips)
                self.assertEqual(len(plan["records"]), 1000)
                for style in pilot.STYLES:
                    self.assertEqual(ids, [r["question_id"] for r in plan["records"] if r["style"] == style])
                for row in plan["records"]:
                    task = plan["bank"][row["question_id"]]["prompt"]
                    request = plan["requests"][row["clip"]]
                    self.assertEqual((row["prompt"], request["text"]),
                                     (pilot.ifeval.INSTRUCTION, task) if placement == "spoken"
                                     else (task, pilot.examples.CARRIER))
                    self.assertEqual(request["style"], row["style"])

    def test_run_reuses_saved_answers_and_rejects_changed_audio(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            audio = out / "spoken/audio"
            for placement in pilot.PLACEMENTS:
                run = out / placement
                path = run / "audio/c.wav"
                path.parent.mkdir(parents=True)
                path.write_bytes(b"test waveform")
                row = dict(question_id="q", order="", style="angry", prompt="instruction", clip="c")
                write_json(run / "plan.json", dict(placement=placement, requests={"c": {"style": "angry"}},
                                                   records=[row]))
                write_json(run / "wav-hashes.json", {"c": digest(path)})
            with (
                patch.object(pilot, "gpu", return_value=nullcontext()),
                patch.object(pilot.qwen, "load_model") as load,
                patch.object(pilot.qwen, "generate_text", return_value=("response", 1)) as infer,
            ):
                load.return_value = object(), unittest.mock.Mock()
                pilot.generate(out, audio, check_only=True)
                load.assert_not_called()
                pilot.generate(out, audio)
                pilot.generate(out, audio)
                load.assert_called_once()
                self.assertEqual(infer.call_count, 2)
                for placement in pilot.PLACEMENTS:
                    saved = next((out / placement / "natural/answers").glob("*.json"))
                    self.assertEqual(json.loads(saved.read_text())["response"], "response")
                (audio / "c.wav").write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "changed spoken recording"):
                    pilot.generate(out, audio)
