import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from v2 import vox_utterances as v
from v2.tests.test_raw_bbh_pilot import audio


class Utterances(unittest.TestCase):
    def test_match_prompts_resume_and_separate_controls(self):
        bank = {str(i): dict(prompt=str(i)) for i in range(100)}
        with TemporaryDirectory() as tmp, patch.object(v.pilot, "sample", return_value=(bank, list(bank))), \
             patch.dict(os.environ, AZURE_SPEECH_KEY="test", AZURE_SPEECH_REGION="eastus"), \
             patch.object(v.azure, "synthesize", side_effect=[audio()[:-1]+bytes([i]) for i in range(10)]) as synth:
            plans = [v.prepare(Path(tmp)/name, text) for name,text in v.WORDS.items()]
            self.assertEqual(plans[0]["records"], plans[1]["records"])
            self.assertEqual(len(plans[0]["records"]), 500)
            self.assertNotEqual(plans[0]["audio"]["neutral"], plans[1]["audio"]["neutral"])
            self.assertEqual([v.prepare(Path(tmp)/name, text) for name,text in v.WORDS.items()], plans)
            self.assertEqual(synth.call_count, 10)

    def test_duplicate_launch(self):
        with TemporaryDirectory() as tmp, patch.object(v, "OUT", Path(tmp)), \
             v.lock(Path(tmp)/"worker.lock"), patch.object(v.subprocess,"Popen") as spawn:
            v.start()
            spawn.assert_not_called()

    def test_pinned_snapshots_without_main_ref(self):
        with TemporaryDirectory() as tmp:
            for model, rev in v.pilot.MODEL["checkpoint"].items():
                snap = Path(tmp)/("models--"+model.replace("/", "--"))/"snapshots"/rev
                snap.mkdir(parents=True)
                (snap/"config.json").write_text("{}")
                (snap/"pytorch_model.bin").write_bytes(b"weights")
            v.check_hub(Path(tmp))
            (snap/"pytorch_model.bin").unlink()
            with self.assertRaisesRegex(ValueError, "Missing weights"):
                v.check_hub(Path(tmp))
