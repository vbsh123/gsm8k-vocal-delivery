from contextlib import contextmanager, redirect_stdout
from pathlib import Path
import io
import tempfile
import unittest
from unittest.mock import patch

import torch

import kimi_ifeval_full as run


class Layer(torch.nn.Module):
    def forward(self, x):
        return (x,)


class Sampler:
    def sample_text_logits(self, logits):
        return logits.argmax(-1)


class Decoder:
    budget = 2048

    def __init__(self):
        self.layers = [Layer() for _ in range(13)]
        self.edits = []

    def generate(self, style, prompt):
        assert style == 'neutral'
        row = []
        for i in range(25):
            h = torch.zeros(1, 5 if i == 0 else 1, 3)
            y = self.layers[12](h)[0]
            assert not y[:, :-1].any()
            Sampler().sample_text_logits(y[0, -1])
            row.append(y[0, -1, 2].item())
        self.edits.append(row)
        return dict(response=str(row))


class FullTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for mod, name, value in [(run, 'OUT', self.root / 'full'), (run.pilot, 'OUT', self.root / 'first'),
                                 (run.fit, 'SOURCE', self.root / 'source')]:
            p = patch.object(mod, name, value)
            p.start()
            self.addCleanup(p.stop)
        self.vectors = {name: torch.tensor([0., 0., float(i)]) for i, name in enumerate(run.MODES, 1)}
        self.controls = {('q', style): dict(response=style, metrics=self.metric(style == 'angry'))
                         for style in ('neutral', 'angry')}

    @staticmethod
    def metric(v):
        return dict(strict_prompt=v, loose_prompt=v)

    def test_all_12_edits_continue_past_17_and_resume(self):
        model = Decoder()
        self.assertEqual(set(run.ARMS.values()), {(k, s) for k in ('divergence', 'aligned', 'first')
                                                 for s in (0.5, 1, 1.5, 2)})
        with patch.object(run.fit, 'checked_input', return_value=('neutral', '')) as check:
            for _ in range(2):
                run.evaluate(model, Sampler, ['q'], self.controls, 'pilot', 'receipt', self.vectors)
            check.assert_called_once_with(run.fit.SOURCE, self.controls['q', 'neutral'])
        self.assertEqual(model.edits, [[self.vectors[m][2].item() * s] * 25 for m, s in run.ARMS.values()])
        self.assertFalse(model.layers[12]._forward_hooks)
        with self.assertRaises(ValueError):
            run.answer('q', 'divergence-all-x1', 'stale')

    def test_prediction_mismatch_stops_before_saving(self):
        with patch.object(run.fit, 'checked_input', return_value=('neutral', '')), \
                patch.object(run.pilot, 'answer', return_value={'first_token': 0}):
            with self.assertRaisesRegex(ValueError, 'First prediction differs'):
                run.evaluate(Decoder(), Sampler, ['q'], self.controls, 'pilot', 'receipt', self.vectors)
        self.assertIsNone(run.answer('q', 'divergence-all-x1', 'receipt'))

    def test_frozen_vectors(self):
        run.pilot.OUT.mkdir()
        d = {m: torch.ones(1, 3584) for m in run.MODES}
        torch.save(dict(protocol='pilot', vectors=d), run.pilot.OUT / 'vectors.pt')
        self.assertEqual(run.load_vectors('pilot')['first'].shape, (3584,))
        with self.assertRaisesRegex(ValueError, 'another pilot'):
            run.load_vectors('unrelated')

    def test_summary_excludes_partial_prompt_and_rejects_incomplete_final(self):
        run.write_json(run.fit.SOURCE / 'plan.json', dict(bank={}))
        run.write_json(run.OUT / 'protocol.json', {})
        for a in run.ARMS:
            run.save('q', a, 'h', 'yes')
        run.save('partial', next(iter(run.ARMS)), 'h', 'no')
        with patch.object(run, 'prepare', return_value=(['q', 'partial'], self.controls, 'pilot', 'h')), \
                patch.object(run.fit.ifeval, 'score', side_effect=lambda c,b,rows: [
                    self.metric(r['response'] == 'yes') for r in rows]) as score, \
                redirect_stdout(io.StringIO()) as log:
            run.summary()
            self.assertEqual(len(score.call_args.args[2]), 12)
            self.assertIn('13/24 full-answer edits. 1/2 matched', log.getvalue())
            with self.assertRaisesRegex(RuntimeError, 'Incomplete'):
                run.summary(final=True)
            self.assertFalse((run.OUT / 'paired.json').exists())

    def test_worker_waits_before_loading_and_reuses_neutral(self):
        order = []

        @contextmanager
        def record(path, wait):
            self.assertTrue(wait)
            order.append(path)
            yield

        def prepare():
            self.assertEqual(order, [run.pilot.OUT / 'worker.lock', run.HANDOFF / 'queue.lock'])
            return ['q'], self.controls, 'pilot', 'h'

        with patch.object(run, 'lock', record), patch.object(run, 'prepare', prepare), \
                patch.object(run, 'reuse_audit'), patch.object(run.pilot, 'answer', return_value={'response':'neutral'}), \
                patch.object(run.subprocess, 'run') as sub, patch.object(run, 'summary') as summary:
            run.worker()
            self.assertEqual(sub.call_args.args[0][-1], 'generate')
            summary.assert_called_once_with(final=True)

    def test_reuse_only_matching_audit(self):
        folder = self.root / 'audit'
        base = self.root / 'base'
        run.write_json(base / 'protocol.json', {})
        run.write_json(base / 'vectors.pt', {})
        name = 'aligned-all-L12-x2'
        for a in (name, 'neutral'):
            run.write_json(folder / 'screen' / a / 'q.json', dict(arm=a, q='q', response=a))
        spec = dict(base=run.digest(base / 'protocol.json'), vectors=run.digest(base / 'vectors.pt'),
                    dev=['q'], budget=2048, start='neutral', target='angry', arms=[['aligned-all',12,2]])
        with patch.object(run.audit, 'OUT', folder), patch.object(run.audit, 'BASE', base):
            run.write_json(folder / 'protocol.json', dict(spec, budget=1024))
            run.reuse_audit(['q'], self.controls, 'h')
            self.assertIsNone(run.answer('q','aligned-all-x2','h'))
            run.write_json(folder / 'protocol.json', spec)
            run.reuse_audit(['q'], self.controls, 'h')
            self.assertEqual(run.answer('q','aligned-all-x2','h')['response'], name)
