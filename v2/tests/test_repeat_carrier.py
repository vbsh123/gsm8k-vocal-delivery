import os
import tempfile
import unittest
import wave
from contextlib import redirect_stdout
from io import BytesIO, StringIO
from pathlib import Path
from unittest.mock import patch

from v2 import repeat_carrier as rc


def wav(sample=1):
    stream = BytesIO()
    with wave.open(stream, "wb") as w:
        w.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
        w.writeframes(bytes([sample, 0]) * 8)
    return stream.getvalue()


class TestRepeat(unittest.TestCase):
    def test_pcm(self):
        self.assertEqual(rc.pcm_hash(wav()), rc.pcm_hash(wav() + b"metadata"))
        self.assertNotEqual(rc.pcm_hash(wav()), rc.pcm_hash(wav(2)))
        with self.assertRaises(ValueError):
            rc.pcm_hash(wav()[:-2])

    @patch.dict(os.environ, AZURE_SPEECH_REGION="test", AZURE_SPEECH_KEY="test")
    @patch.object(rc.azure, "synthesize")
    def test_resume_and_summary(self, synth):
        with tempfile.TemporaryDirectory() as name, redirect_stdout(StringIO()):
            out = Path(name)
            synth.side_effect = [wav(), RuntimeError("interrupted")]
            with self.assertRaises(RuntimeError):
                rc.run(out, True)
            synth.side_effect = None
            synth.return_value = wav(2)
            result = rc.run(out, True)
            self.assertEqual(synth.call_count, 51)
            self.assertEqual(len(set(c.args[0] for c in synth.call_args_list)), 5)
            self.assertEqual(len({r["pcm"] for r in result["neutral"]}), 2)
            self.assertEqual(result, rc.run(out, False))
            self.assertEqual(result, rc.run(out, True))
            self.assertEqual(synth.call_count, 51)
