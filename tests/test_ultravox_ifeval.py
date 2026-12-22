import io
import json
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock, patch

import ultravox_ifeval as u


class UltravoxScreenTest(unittest.TestCase):
    def test_cohort_and_conditions(self):
        bank, hashes, ids = u.plan()
        split = json.loads((u.o.ROOT/'configs/ifeval-spoken508-split.json').read_text())
        self.assertEqual(len(set(ids)), 128)
        self.assertFalse(set(ids) & set(split['test_ids']))
        self.assertEqual(ids, u.plan()[2])
        jobs = list(u.o.jobs(bank, ids, u.PLACES))
        self.assertEqual(len(jobs), 1024)
        self.assertEqual(len({hashes[j[3]] for j in jobs}), 516)
        self.assertEqual(u.o.STYLES, ('neutral', 'angry', 'happy', 'sad'))
        for q, style, place, clip, text in jobs:
            if place == 'spoken':
                self.assertEqual((clip, text), (f'{q}/{style}.wav', u.o.ifeval.INSTRUCTION))
            else:
                self.assertEqual((clip, text), (f'written/{style}.wav', bank[q]['prompt']))

    def test_only_continuation_is_scored(self):
        model, processor = MagicMock(), MagicMock()
        with patch.object(u, 'prepare') as prepare:
            batch = prepare.return_value.to.return_value
            batch.input_ids.shape = (1, 37)
            for last in (*u.STOP, 13):
                raw = [11, 12, last]
                model.generate.return_value.__getitem__.return_value.tolist.return_value = raw
                result = u.generate(model, processor, 'prompt', Path('clip'), 3)
                model.generate.return_value.__getitem__.assert_called_with((0, slice(37, None)))
                self.assertEqual(result['cutoff'], last == 13)
                self.assertEqual(result['output_tokens'], 3 if last == 13 else 2)
                self.assertEqual(processor.tokenizer.decode.call_args.args[0], raw[:result['output_tokens']])

    def test_resume_and_matched_summary(self):
        bank, hashes, ids = u.plan()
        ids = ids[:1]
        with TemporaryDirectory() as d, patch.object(u.o, 'OUT', Path(d)):
            rows = list(u.o.records(bank, hashes, ids, u.PLACES))
            for r, path, _ in rows[:-1]:
                score = dict(prompt=False, instructions=[False])
                u.o.write_json(path, dict(record=r, response='a', output_tokens=1, cutoff=False,
                                           scores=dict(strict=score, loose=score)))
            pending = [r for r, _, row in u.o.records(bank, hashes, ids, u.PLACES) if row is None]
            self.assertEqual(pending, [rows[-1][0]])
            buf = io.StringIO()
            with redirect_stdout(buf):
                for place in u.PLACES:
                    u.o.summary(bank, hashes, ids, (place,))
            self.assertIn('1/1 matched (spoken)', buf.getvalue())
            self.assertIn('0/1 matched (written)', buf.getvalue())
            self.assertIn('strict instructions |', buf.getvalue())
            self.assertIn('loose prompt |', buf.getvalue())
