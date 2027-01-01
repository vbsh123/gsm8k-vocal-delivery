import io
import json
import os
import tempfile
import unittest
import wave
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch
from xml.etree import ElementTree
from zipfile import ZipFile

from v2 import raw_bbh_pilot as pilot


def audio():
    out = io.BytesIO()
    with wave.open(out, "wb") as wav:
        wav.setparams((1, 2, 24000, 0, "NONE", ""))
        wav.writeframes(bytes(64))
    return out.getvalue()


class TestRawPilot(unittest.TestCase):
    def setUp(self):
        d = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.multiple(pilot, OUT=d/"run", PAGE=d/"listen.html", PREVIEW=d/"bbh184.zip"))
        self.enterContext(redirect_stdout(io.StringIO()))

    def test_raw_operators_and_labels(self):
        samples = {"bbh_multistep_0184": "((7 * 2 + 4 - -6) * (6 - 7 - 7 * -2)) =",
                   "bbh_temporal_sequences_0202": "A & B?\nOptions:\n(A) 2pm\n(B) 3pm"}
        clips = pilot.requests(samples)
        self.assertEqual(len(clips), 10)
        for q, text in samples.items():
            rows = [r for r in clips.values() if r["audio_id"] == q]
            self.assertEqual([r["style"] for r in rows], list(pilot.DELIVERIES))
            for r in rows:
                self.assertEqual("".join(ElementTree.fromstring(r["ssml"]).itertext()), text)
                self.assertIn("en-US-JennyNeural", r["ssml"])
                if r["style"] == "happy":
                    self.assertIn('style="cheerful" styledegree="1.5"', r["ssml"])

    def test_sample_is_fit_only(self):
        b = {f"q{i:04}": {"question": "x"*i} for i in range(250)}
        fit, test = pilot.half_split(b)
        for q, (op, sign) in zip(fit, [(op, sign) for op in "+-*" for sign in ("", "-")]):
            b[q]["question"] = f"((1 - {sign}3) {op} (1 + 2)) ="
        self.assertEqual(pilot.choose(pilot.MULTI, b), fit[:6])
        for t in (pilot.TRACK, pilot.TEMP):
            picks = pilot.choose(t, b)
            self.assertEqual(len(picks), 2)
            self.assertFalse(set(picks) & set(test))
            self.assertEqual(picks[-1], max(fit, key=lambda k:len(b[k]["question"])))

    def test_resume_reuse_and_page(self):
        items = {f"bbh_multistep_{i:04}": f"({i} - -2) =" for i in range(175,185)}
        data = audio()
        with ZipFile(pilot.PREVIEW, "w") as z:
            z.writestr("raw.wav", data)
        self.enterContext(patch.object(pilot, "questions", return_value=items))
        self.enterContext(patch.dict(os.environ, {"AZURE_SPEECH_REGION": "region", "AZURE_SPEECH_KEY": "secret"}))
        with self.assertRaisesRegex(ValueError, "reviewed"):
            pilot.main()
        self.enterContext(patch.object(pilot, "PREVIEW_HASH", pilot.sha256(data).hexdigest()))
        with patch.object(pilot.azure, "synthesize", side_effect=[data, RuntimeError("interruption")]):
            with self.assertRaisesRegex(RuntimeError, "interruption"):
                pilot.main()
        self.assertFalse(pilot.PAGE.exists())
        with patch.object(pilot.azure, "synthesize", return_value=data) as service:
            pilot.main()
            self.assertEqual(service.call_count, 48)
            pilot.main()
            self.assertEqual(service.call_count, 48)
        html = pilot.PAGE.read_text()
        self.assertEqual(html.count("<audio "), 50)
        self.assertEqual(html.count("<article "), 10)
        self.assertNotIn("secret", html)
        self.assertEqual(len(json.loads((pilot.OUT/"plan.json").read_text())["requests"]), 50)
        next((pilot.OUT/"audio").glob("*.wav")).write_bytes(b"bad")
        with self.assertRaisesRegex(ValueError, "Audio differs"):
            pilot.main()
