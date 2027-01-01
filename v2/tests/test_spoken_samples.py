import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile
from v2 import spoken_samples as samples


class Samples(unittest.TestCase):
    def test_separate_variants_and_no_answers(self):
        with tempfile.TemporaryDirectory() as d:
            target = Path(d)/"samples.zip"
            clip = Path(d)/"x.wav"
            clip.write_bytes(b"audio")
            cases = [("task", "q", "(1)", "prompt", dict(style="neutral", text=t, answer="secret"), v, clip)
                     for t,v in [("open parenthesis one close parenthesis","run"), ("(1)", "raw")]]
            with patch.object(samples, "cases", return_value=cases):
                samples.export(target)
            with ZipFile(target) as z:
                self.assertNotIn(b"secret", z.read("samples.json"))
                rows = json.loads(z.read("samples.json"))
                self.assertEqual([r['version'] for r in rows], ["run", "raw"])
                self.assertEqual(z.read(rows[1]['file']), b"audio")
            clip.write_bytes(b"corrupt")
            with patch.object(samples, "cases", side_effect=ValueError("bad")):
                with self.assertRaises(ValueError):
                    samples.export(target)
            with ZipFile(target) as z:
                self.assertEqual(z.read("000.wav"), b"audio")
