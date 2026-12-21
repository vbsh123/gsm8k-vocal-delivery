from collections import Counter
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import voxtral_screen as v


class VoxtralScreen(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        out = patch.object(v, 'OUT', Path(tmp.name))
        out.start()
        self.addCleanup(out.stop)
        with redirect_stdout(io.StringIO()):
            self.banks, self.jobs, self.receipt = v.plan()

    def test_partitions_and_audio(self):
        splits = json.loads((v.OUT/'protocol.json').read_text())['splits']
        for task, split in splits.items():
            ids = sum(split.values(), [])
            self.assertEqual(len(split['dev']), 64)
            self.assertEqual(set(ids), set(self.banks[task]))
            self.assertEqual(len(ids), len(set(ids)))
            self.assertEqual(set(split['dev']), {j['q'] for j in self.jobs if j['task'] == task})
        self.assertEqual(Counter((j['task'], j['placement']) for j in self.jobs), {
            ('ifeval', 'spoken'): 128, ('ifeval', 'written'): 128,
            ('pbif', 'written'): 256, ('mathif', 'written'): 128})
        self.assertEqual(len({j['sha256'] for j in self.jobs}), 130)
        for a, b in zip(self.jobs[::2], self.jobs[1::2]):
            self.assertEqual((a['style'], b['style']), ('neutral', 'angry'))
            self.assertNotEqual(a['sha256'], b['sha256'])
            for field in ('task', 'q', 'order', 'placement', 'prompt'):
                self.assertEqual(a[field], b[field])
            task = v.TASKS[a['task']]
            text = task.prompts(self.banks[a['task']][a['q']])[a['order']]
            self.assertEqual(a['prompt'], text if a['placement'] == 'written' else task.INSTRUCTION)

    def test_resume_rejects_mixed_protocol(self):
        job = self.jobs[0]
        self.assertIsNone(v.saved(job, self.receipt))
        v.write_json(v.answer_path(job), dict(job=job, protocol=self.receipt, response='ok'))
        self.assertEqual(v.saved(job, self.receipt)['response'], 'ok')
        with self.assertRaises(ValueError):
            v.saved(job, 'changed')

    def test_only_matched_and_separate_orders(self):
        group = [j for j in self.jobs if j['task'] == 'pbif']
        for job in group[:5]:
            v.write_json(v.answer_path(job), dict(job=job, protocol=self.receipt,
                         response='test', output_tokens=1, cutoff=False))
        output = io.StringIO()
        with patch.object(v.pbif, 'score', return_value=[
                dict(constraints=x) for x in [0., 1., 1., 0.]]) as score, redirect_stdout(output):
            v.summarize(self.banks, self.jobs, self.receipt)
        self.assertEqual(len(score.call_args.args[2]), 4)
        self.assertIn('tau+1 constraints N=1 0.0% → 100.0%', output.getvalue())
        self.assertIn('tau-1 constraints N=1 100.0% → 0.0%', output.getvalue())
        self.assertFalse((v.OUT/'pbif/paired.json').exists())

    def test_prompt_weighted_instruction_scores(self):
        jobs = self.jobs[:2] + self.jobs[4:6]
        for job in jobs:
            v.write_json(v.answer_path(job), dict(job=job, protocol=self.receipt,
                         response='test', output_tokens=1, cutoff=False))
        with patch.object(v.ifeval, 'score', return_value=[
                dict(strict_instructions=x) for x in [[True, True], [False, True], [False], [True]]
        ]), redirect_stdout(io.StringIO()):
            v.summarize(self.banks, jobs, self.receipt)
        row = json.loads((v.OUT/'ifeval/paired.json').read_text())['results']['spoken strict_instructions']
        self.assertEqual((row['n'], row['before'], row['after']), (2, .5, .75))
