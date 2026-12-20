import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

import diffa1_pilot as pilot
import omni_diagnose as diagnostic
import omni_ifeval as omni


class DiagnosticTests(unittest.TestCase):
    def test_stop_and_nontext(self):
        tokenizer = Mock()
        tokenizer.decode.side_effect = lambda ids, **kwargs: ' '.join(map(str, ids))
        row = diagnostic.decode(tokenizer, [omni.EOT, 3, 4, 5])
        self.assertEqual(row['response'], '')
        self.assertIn('3 4 5', row['raw_head'])
        row = diagnostic.decode(tokenizer, [151700, 151701, omni.EOS, 9])
        self.assertEqual((row['special'], row['stop']), (2, 2))
        self.assertGreater(diagnostic.decode(tokenizer, [3]*30)['repeat3'], .9)

    def test_matched_pilot_and_resume(self):
        bank, hashes, ids = omni.plan()
        self.assertTrue(set(diagnostic.QUESTIONS).issubset(ids[:4]))
        self.assertNotEqual(pilot.OUT, omni.OUT)
        score = {'prompt': True, 'instructions': [True, False]}
        with tempfile.TemporaryDirectory() as tmp, patch.object(pilot, 'OUT', Path(tmp)):
            for i, (q, s, _, clip, prompt) in enumerate(omni.jobs(bank, ids[:4], ('spoken',))):
                if i == 15:
                    break
                pilot.write_json(pilot.OUT / q / (s + '.json'), dict(question_id=q, style=s,
                    prompt=prompt, audio_sha256=hashes[clip], response='response',
                    scores={'strict': score, 'loose': score}))
            with redirect_stdout(io.StringIO()) as out:
                pilot.results(bank, hashes, ids[:4])
            self.assertIn('15/16 answers · 3 matched', out.getvalue())
            self.assertIn('strict instructions | 50.0%', out.getvalue())
            with patch.object(pilot, 'load') as load, redirect_stdout(io.StringIO()):
                pilot.results(bank, hashes, ids[:3], generate=True)
                load.assert_not_called()
                with self.assertRaises(ValueError):
                    pilot.results(bank, dict.fromkeys(hashes, 'wrong'), ids[:1])
