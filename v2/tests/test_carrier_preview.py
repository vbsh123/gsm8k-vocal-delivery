import base64
from contextlib import redirect_stdout
from io import BytesIO, StringIO
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import wave

from v2 import carrier_preview as job


def clip(n):
    out = BytesIO()
    with wave.open(out, "wb") as f:
        f.setparams((1, 2, 24000, 0, "NONE", ""))
        f.writeframes(bytes([n, 0])*24000)
    return out.getvalue()


class Preview(unittest.TestCase):
    @patch.dict("os.environ", AZURE_SPEECH_KEY="dummy-key", AZURE_SPEECH_REGION="test")
    def test_exact_requests_replay_and_export(self):
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            out = Path(tmp)
            page = out / "preview.html"
            wavs = [clip(i) for i in range(10)]
            with patch.object(job.azure, "synthesize", side_effect=wavs) as synth:
                job.run(out, page)
                job.run(out, page)
                self.assertEqual(synth.call_count, 10)
                expected = [job.azure.azure_ssml("Complete the task provided in the text.", s, v, 1.5)
                            for s in ("neutral","angry","happy","sad","terrified")
                            for v in ("en-US-AriaNeural","en-US-DavisNeural")]
                self.assertEqual([c.args[0] for c in synth.call_args_list], expected)
            html = page.read_text()
            self.assertNotIn("dummy-key", html + (out/"plan.json").read_text())
            self.assertEqual([base64.b64decode(b) for b in re.findall('data:audio/wav;base64,([^"]+)',html)],wavs)
            (out/"Davis-sad.wav").write_bytes(clip(42))
            with self.assertRaises(ValueError):
                job.run(out, page)

    @patch.dict("os.environ", AZURE_SPEECH_KEY="dummy-key", AZURE_SPEECH_REGION="test")
    def test_interruption(self):
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            out = Path(tmp)
            page = out / "preview.html"
            with patch.object(job.azure, "synthesize", side_effect=[clip(1),RuntimeError()]):
                with self.assertRaises(RuntimeError):
                    job.run(out, page)
            self.assertFalse(page.exists())
            with patch.object(job.azure, "synthesize", side_effect=[clip(i) for i in range(2,11)]) as synth:
                job.run(out,page)
                self.assertEqual(synth.call_count,9)
