import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile
from v2 import kimi_spoken_remaining as job


class Remaining(unittest.TestCase):
    def test_exact_complement_and_original_audio(self):
        split = json.loads(job.SPLIT.read_bytes())
        saved = split["collection_ids"] + split["test_ids"]
        extra = [f"new_{i}" for i in range(33)]
        bank = {q: {"prompt": "Do not leak this prompt."} for q in saved + extra}
        with TemporaryDirectory() as tmp:
            run = Path(tmp)
            zpath = run / "clips.zip"
            index = {}
            with ZipFile(zpath, "w") as z:
                for q in extra:
                    for s in job.STYLES_ALL:
                        name = f"{q}/{s}.wav"
                        z.writestr(name, name.encode())
                        index[name] = hashlib.sha256(name.encode()).hexdigest()
            sha = hashlib.sha256(json.dumps(index, sort_keys=True).encode()).hexdigest()
            with patch.object(job.ifeval,"examples",return_value=bank), \
                    patch.multiple(job, SOURCE=zpath, OUT=run, INDEX=sha):
                plan = job.prepare()
                self.assertEqual(set(plan["bank"]),set(extra))
                self.assertEqual(len(plan["audio"]),165)
                self.assertEqual(len(plan["records"]),165)
                self.assertEqual(plan["budget"],1024)
                self.assertEqual({r["prompt"] for r in plan["records"]},{"Follow the instructions in the audio."})
                self.assertEqual(plan,job.prepare())
                (run/"audio/new_0-neutral.wav").write_bytes(b"other")
                with self.assertRaisesRegex(ValueError, "Changed saved"):
                    job.prepare()
