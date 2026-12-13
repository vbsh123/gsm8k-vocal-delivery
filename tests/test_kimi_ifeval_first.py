from contextlib import redirect_stdout
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
import kimi_ifeval_first as run


class Block(torch.nn.Module):
    def forward(self, x):
        return (x,)


class Sampler:
    def sample_text_logits(self, logits):
        return logits.argmax(-1)


class Decoder:
    """Use a difference at a known step, with channel 5 depending on the prefix."""
    budget = 2048

    def __init__(self, index, end):
        self.index = index
        self.end = end
        self.layers = [Block() for _ in range(13)]

    def generate(self, style, prompt):
        tokens = []
        for i in range(self.budget):
            h = torch.zeros(1, 2, 6)
            token = 3 if i == self.end else 2 if style == 'angry' and i == self.index else 1
            h[0,-1,token] = 10
            h[0,-1,4] = (i+1) if style == 'angry' else 0
            h[0,-1,5] = sum(tokens)
            h = self.layers[12](h)[0]
            token = Sampler().sample_text_logits(h[0,-1,:4]).item()
            tokens.append(token)
            if token == 3:
                break
        return dict(response=str(tokens))


def collect(index, end):
    m = Decoder(index, end)
    n, a = ('neutral',''), ('angry','')
    neutral = run.fit.trace(m, Sampler, n, short=True, layers=(12,))
    donor = run.fit.trace(m, Sampler, a, forced=neutral['ids'], layers=(12,))
    pooled, positions = run.fit.aligned_difference(neutral, donor, (12,))
    saved = dict(positions=positions, aligned={12:pooled[0]})
    pair = run.collect(m, Sampler, n, a, saved)
    assert m.budget == 2048 and not m.layers[12]._forward_hooks
    return pair


class FirstTests(unittest.TestCase):
    def test_early_late_and_no_divergence(self):
        for index in [0, 2, 16, 17, 80, 258]:
            p = collect(index, 300)
            self.assertEqual(p['prediction'], index+1)
            self.assertEqual(p['divergence'].tolist(), [0, -10, 10, 0, index+1, 0])
            self.assertEqual(p['early'][:,5].tolist(), [0]*5)
        identical = collect(None, 1)
        self.assertIsNone(identical['prediction'])
        self.assertIsNone(identical['divergence'])
        self.assertEqual(len(identical['early']), 2)
        self.assertIsNone(collect(None, 16)['prediction'])

    def test_position_means_exclude_missing_positions(self):
        p = collect(2, 10)
        q = collect(None, 1)
        q['early'] *= 3
        early, div = run.average([p, q])
        self.assertEqual(early[:,4].tolist(), [2,4,3,4,5])
        self.assertTrue(torch.equal(div,p['divergence']))
        self.assertEqual({(m,s) for m,s in run.ARMS.values() if m != 'aligned'},
                         {(m,s) for m in ['first','positions','divergence'] for s in [1,1.5,2]})

    def test_last_position_only_and_hook_cleanup(self):
        layer = Block()
        for count in [1,5]:
            h = torch.zeros(1,3,2)
            with run.edit(layer, torch.arange(1,count+1)[:,None].expand(-1,2), 1.5):
                for step in range(7):
                    y = layer(h)[0]
                    self.assertEqual(y[0,:-1].sum(),0)
                    self.assertEqual(y[0,-1,0],1.5*(step+1) if step<count else 0)
            self.assertFalse(layer._forward_hooks)

    def test_neutral_only_dev_resume_and_scoring(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(run,'OUT',Path(tmp)), \
                patch.object(run.fit,'checked_input',return_value=('neutral','')) as check, \
                redirect_stdout(io.StringIO()):
            m = Decoder(0,5)
            text = m.generate('neutral','')['response']
            def metric(y):
                return dict(strict_prompt=y, loose_prompt=y)
            controls = {('q','neutral'):dict(response=text,metrics=metric(False)),
                        ('q','angry'):dict(metrics=metric(True))}
            vectors = {method:torch.zeros(5 if method=='positions' else 1,6) for method,_ in run.ARMS.values()}
            vectors['first'][0,2] = 7
            run.evaluate(m,Sampler,['q'],controls,'receipt',vectors)
            check.assert_called_once_with(run.fit.SOURCE,controls['q','neutral'])
            self.assertEqual(run.answer('q','first-x1','receipt')['first_token'],1)
            self.assertEqual(run.answer('q','first-x1.5','receipt')['first_token'],2)
            with patch.object(m, 'generate', side_effect=AssertionError):
                run.evaluate(m,Sampler,['q'],controls,'receipt',vectors)
            with self.assertRaises(ValueError):
                run.answer('q','first-x1','wrong')
            with patch.object(run,'prepare',return_value=({'dev':['q']},controls,'receipt')), \
                    patch.object(run.old,'answers',return_value=[('q',text)]), \
                    patch.object(run.fit,'SOURCE',Path(tmp)), \
                    patch.object(run.fit.ifeval,'score',side_effect=lambda c,b,rows:[metric(r['response']!=text) for r in rows]):
                run.write_json(Path(tmp)/'plan.json',dict(bank={}))
                run.summary(final=True)
                scores = run.fit.read(Path(tmp)/'paired.json')['results']
                self.assertEqual(scores['first-x2']['strict_prompt']['wins'],1)
                self.assertEqual(scores['first-x1']['strict_prompt']['wins'],0)
                self.assertEqual(len(scores),12)

    def test_worker_waits_before_touching_model_cache(self):
        from contextlib import contextmanager
        import os
        import phi4_livebench as live

        order = []

        @contextmanager
        def record(path, wait):
            self.assertTrue(wait)
            order.append(path)
            yield

        with patch.dict(os.environ), patch.object(run, 'lock', record), \
                patch.object(run, 'prepare', return_value=({'dev':['q']}, {}, 'h')), \
                patch.object(run.old, 'answers'), patch.object(run, 'answer', return_value=None), \
                patch.object(run.space, 'space_needed', return_value=200), \
                patch.object(run.shutil, 'disk_usage', return_value=type('Usage', (), dict(free=100))), \
                patch.object(run, 'gpu', return_value=io.StringIO()), \
                patch.object(run.space, 'reclaim_weights') as reclaim, patch.object(run.subprocess, 'run') as sub:
            with self.assertRaisesRegex(RuntimeError, 'GiB free'):
                run.worker(False)
            reclaim.assert_not_called()
            sub.assert_not_called()
            self.assertEqual(order[-2:], [live.OUT/'worker.lock',run.HANDOFF/'queue.lock'])
