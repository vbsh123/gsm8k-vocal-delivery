import io
import tempfile
import unittest
from contextlib import nullcontext, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import torch

from v2 import kimi_dev_layers as job
from v2.utils import digest, write_json


class DevLayers(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.output = self.root / job.SPLIT
        self.console = io.StringIO()
        self.enterContext(redirect_stdout(self.console))
        sweep = job.sweep
        self.enterContext(patch.object(sweep, 'OUT', self.root))
        self.enterContext(patch.object(sweep.fit, 'SOURCE', self.root))
        self.enterContext(patch.object(job, 'ARCHIVE', self.root / 'export.tar.gz'))
        split = sweep.fit.partition(job.read(sweep.fit.SPLIT))
        self.ids = split['dev']
        self.spec = dict(splits=split, model={'budget': 1024})
        self.inputs = {(q, 'neutral'): (q, 'prompt') for q in self.ids}
        self.enterContext(patch.object(sweep, 'prepare', return_value=(self.spec, self.inputs, 'original')))
        write_json(self.root / 'protocol.json', self.spec)
        write_json(self.root / 'plan.json', dict(bank={}))
        torch.save(dict(protocol='original', ids=split['fit'], vectors=torch.ones(28, 3584)),
                   self.root / 'vectors.pt')
        metrics = {}
        for src in job.REUSE.values():
            metrics[src] = []
            for q in self.ids:
                write_json(self.root / 'dev' / src / (q + '.json'),
                           dict(q=q, protocol='original', arm=src, response='pass'))
                metrics[src].append(dict(strict_prompt=True, loose_prompt=True))
        pilot = self.root / 'dev/paired.json'
        write_json(pilot, dict(protocol='original', arms=sweep.DEV, ids=self.ids, metrics=metrics))
        write_json(self.root / 'selection.json', dict(protocol='original', vectors=digest(self.root / 'vectors.pt'),
                                                       dev=digest(pilot)))

    def test_isolated_dev_only_resume_score_and_report_ties(self):
        class Decoder:
            settings = self.spec['model']
            layers = [torch.nn.Linear(1, 1) for _ in range(28)]
            calls = []

            def generate(inner, q, prompt):
                inner.calls.append(q)
                return dict(response='pass')
        model = Decoder()
        self.enterContext(patch.object(job, 'lock', return_value=nullcontext()))
        self.enterContext(patch.object(job, 'gpu', nullcontext))
        self.enterContext(patch.object(job.sweep.fit, 'Kimi', return_value=model))
        self.enterContext(patch.object(job.sweep, 'checked_inputs', side_effect=lambda x: x))
        self.enterContext(patch.object(job.sweep.fit.ifeval, 'score', side_effect=lambda cache,bank,rows:
            [dict(strict_prompt=True, loose_prompt=True) for r in rows]))
        job.generate()
        self.assertEqual(len(model.calls), 27 * 64)
        self.assertEqual(set(model.calls), set(self.ids))
        self.assertEqual(set(map(tuple, job.ARMS.values())), {('all', i, 1) for i in range(28)})
        self.assertFalse((self.root / 'test').exists())
        self.assertFalse((self.root / 'test-x1').exists())
        self.assertEqual(job.read(self.root / 'dev/neutral' / (self.ids[0]+'.json'))['protocol'], 'original')
        (self.output / 'divergence-all-L03-x1' / (self.ids[0]+'.json')).unlink()
        job.generate()
        self.assertEqual(len(model.calls), 1729)
        job.summary(final=True)
        self.assertTrue(job.ARCHIVE.is_file())
        self.assertIn('Highest strict score: L00, L01', self.console.getvalue())
        self.assertIn('L26, L27', self.console.getvalue())

    def test_refuse_changed_vectors(self):
        (self.root / 'vectors.pt').write_bytes(b'changed')
        with self.assertRaises(ValueError):
            job.prepare()

    def test_refuse_overlapping_fit(self):
        self.spec['splits']['fit'][0] = self.ids[0]
        with self.assertRaises(ValueError):
            job.prepare()

    def test_refuse_wrong_control(self):
        write_json(self.root / 'dev/neutral' / (self.ids[0]+'.json'),
                   dict(protocol='different', q=self.ids[0], arm='neutral', response='other'))
        with self.assertRaises(ValueError):
            job.prepare()
