from contextlib import contextmanager, redirect_stdout
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

import kimi_ifeval_overnight as run


class Block(torch.nn.Module):
    def forward(self, x):
        return (x,)


class Sampler:
    def sample_text_logits(self, logits):
        return logits.argmax(-1)


class Decoder:
    budget = 2048

    def __init__(self, index=18):
        self.index = index
        self.layers = [Block() for _ in range(28)]
        self.edits = []

    def generate(self, style, prompt):
        tokens = []
        for i in range(min(self.budget, 25)):
            for layer, block in enumerate(self.layers):
                h = torch.zeros(1, 2, 4)
                h[0, -1, 2 if style == 'angry' and i == self.index else 1] = 10
                if style == 'angry':
                    h[0, -1, 3] = layer + 1
                y = block(h)[0]
                if not torch.equal(y, h):
                    assert not y[:, :-1].any()
                    self.edits.append((i, layer, y[0, -1, 3].item()))
            tokens.append(Sampler().sample_text_logits(y[0, -1, :3]).item())
        return dict(response=str(tokens), response_tokens=len(tokens))


class OvernightTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        for module, folder in [(run, 'test'), (run.dev, 'dev'), (run.first, 'first')]:
            p = patch.object(module, 'OUT', Path(tmp.name) / folder)
            p.start()
            self.addCleanup(p.stop)
        self.n, self.a = ('neutral', ''), ('angry', '')
        self.expected = torch.tensor([0., -10., 10., 13.])
        self.controls = {(q, style): dict(metrics=dict.fromkeys(run.METRICS, style == 'angry'))
                         for q in ('q', 'r') for style in ('neutral', 'angry')}

    def test_pilot_selection_and_both_strengths(self):
        results = {name: {metric: dict(pairs=64, steered_correct=15) for metric in run.METRICS}
                   for name in run.dev.ARMS}
        results['divergence-all-x2']['strict_prompt']['steered_correct'] = 21
        results['divergence-all-x1']['loose_prompt']['steered_correct'] = 25
        results['aligned-all-x1.5']['loose_prompt']['steered_correct'] = 22
        path = run.dev.OUT / 'paired.json'
        with self.assertRaises(RuntimeError):
            run.select('pilot')
        run.write_json(path, dict(protocol='pilot', results=results))
        selected = run.select('pilot')
        self.assertEqual(selected, dict(divergence=2, aligned=1.5, first=0.5))
        arms = run.plan(selected)
        self.assertEqual(list(arms)[:4], ['divergence-L12-x2', 'aligned-L12-x1.5',
                                           'first-L12-x0.5', 'divergence-L12-x1'])
        self.assertEqual(len(arms), 58)
        self.assertEqual({(l, s) for m, l, s in arms.values() if m == 'divergence'},
                         {(l, s) for l in range(28) for s in [1, 2]})
        self.assertEqual(len(run.plan(dict(selected, divergence=1.5))), 59)
        with self.assertRaises(ValueError):
            run.select('wrong')
        results['first-all-x2']['strict_prompt']['pairs'] = 63
        run.write_json(path, dict(protocol='pilot', results=results))
        with self.assertRaisesRegex(ValueError, 'Incomplete'):
            run.select('pilot')

    def test_one_pair_at_first_and_later_predictions(self):
        for prediction in (1, 19):
            model = Decoder(prediction - 1)
            delta = run.collect_pair(model, Sampler, self.n, self.a, prediction, self.expected)
            self.assertEqual(delta[:, 3].tolist(), list(range(1, 29)))
            self.assertEqual(model.budget, 2048)
            self.assertFalse(any(layer._forward_hooks for layer in model.layers))
        for prediction in (18, 20):
            with self.assertRaisesRegex(ValueError, 'First disagreement'):
                run.collect_pair(model, Sampler, self.n, self.a, prediction, self.expected)
        with self.assertRaisesRegex(ValueError, 'Replayed L12'):
            run.collect_pair(model, Sampler, self.n, self.a, 19, self.expected + 1)

    def test_layer_bank_uses_only_divergent_fit_pairs_and_resumes(self):
        spec = dict(first='src', divergent=1, splits=dict(fit=['q', 'r']))
        for q, pred, delta in [('q', 19, self.expected), ('r', None, None)]:
            run.fit.save_tensor(run.first.OUT / 'pairs' / f'{q}.pt',
                                dict(q=q, protocol='src', prediction=pred, divergence=delta))
        args = Decoder(), Sampler, spec, self.controls, 'h', self.expected
        with patch.object(run, 'WIDTH', 4), patch.object(run.fit, 'checked_input',
                                                        side_effect=[self.n, self.a]) as inputs:
            bank = run.layer_bank(*args)
            self.assertTrue(torch.equal(bank[12], self.expected))
            self.assertEqual(bank[27, 3], 28)
            self.assertTrue(torch.equal(run.layer_bank(*args), bank))
            (run.OUT / 'divergence.pt').unlink()
            self.assertTrue(torch.equal(run.layer_bank(*args), bank))
            self.assertEqual(inputs.call_count, 2)

    def test_held_out_only_all_steps_resumable(self):
        name = 'divergence-L02-x2'
        spec = dict(arms={name: ['divergence', 2, 2]}, splits=dict(fit=['r'], test=['q']))
        model = Decoder()
        with patch.object(run.fit, 'checked_input', return_value=self.n) as checked:
            for _ in range(2):
                run.evaluate(model, spec, self.controls, 'h', name, torch.tensor([0., 0., 0., 3.]))
            checked.assert_called_once_with(run.fit.SOURCE, self.controls['q', 'neutral'])
        self.assertEqual(model.edits, [(i, 2, 6) for i in range(25)])
        self.assertFalse(model.layers[2]._forward_hooks)
        self.assertIsNone(run.read_answer('r', name, 'h'))
        with self.assertRaises(ValueError):
            run.read_answer('q', name, 'other')

    def test_live_scores_match_partial_ids_and_final_cache(self):
        spec = dict(splits=dict(test=['q', 'r']))
        args = 'arm', spec, self.controls, 'h', {}
        folder = run.OUT / 'answers/arm'
        run.write_json(folder / 'r.json', dict(q='r', arm='arm', protocol='h', response='yes'))
        with patch.object(run.fit.ifeval, 'score', side_effect=lambda c, b, rows: [
                dict.fromkeys(run.METRICS, row['response'] == 'yes') for row in rows]) as scorer:
            live = run.scored(*args)['strict_prompt']
            self.assertEqual((live['pairs'], live['recovered']), (1, 1))
            with self.assertRaisesRegex(RuntimeError, 'Incomplete'):
                run.scored(*args, final=True)
            run.write_json(folder / 'q.json', dict(q='q', arm='arm', protocol='h', response='no'))
            stats = run.scored(*args, final=True)
            self.assertEqual(stats['loose_prompt']['gain_pp'], 50)
            self.assertEqual(stats, run.scored(*args))
            self.assertEqual(scorer.call_count, 2)

    def test_waits_for_pilot_before_selecting(self):
        order = []

        @contextmanager
        def record(path, wait):
            self.assertTrue(wait)
            order.append(path)
            yield

        def prepare():
            self.assertEqual(order, [run.dev.OUT / 'worker.lock', run.HANDOFF / 'queue.lock'])
            return dict(arms={'test': []}, selected={'first': 1}), {}, 'receipt'

        with patch.object(run, 'lock', record), patch.object(run, 'prepare', prepare), \
                patch.object(run.subprocess, 'run') as sub, patch.object(run, 'summary') as summary, \
                redirect_stdout(io.StringIO()):
            run.worker()
            self.assertEqual(sub.call_args.args[0][-1], 'generate')
            summary.assert_called_once_with(final=True)
