import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch

import qwen25_l20 as l
from qwen25_l20 import sweep, write_json, digest


class Layer(torch.nn.Module):
    def forward(self, hidden):
        return hidden, 'cache'


class L20(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        for module, name in [(l, 'follow'), (sweep, 'base')]:
            ctx = patch.object(module, 'OUT', Path(tmp.name)/name)
            ctx.start()
            self.addCleanup(ctx.stop)
        self.model = NS(thinker=NS(model=NS(layers=[Layer() for _ in range(28)]),
                                    config=NS(text_config=NS(hidden_size=2))),
                        config=NS(thinker_config=NS(audio_token_index=9)), device='cpu')
        self.calls = []

    def generate(self, model, processor, x, budget):
        self.assertEqual((budget, x.style), (1024, 'neutral'))
        hooked = [i for i, layer in enumerate(model.thinker.model.layers) if layer._forward_hooks]
        if hooked:
            self.assertEqual(hooked, [8])
        for n in [4, 1]:
            h = torch.zeros(1, n, 2)
            for layer in model.thinker.model.layers:
                h, _ = layer(h)
            self.assertFalse(h[:, :-1].any())
            self.assertEqual(h[0, -1, 0], h[0, -1, 1])
        value = int(h[0, -1, 0])
        self.calls.append(value)
        return str(value), [7]

    def inputs(self, key, style):
        return NS(style=style, input_ids=torch.tensor([[1, 9, 9, 2]]))

    def test_queue_and_both_signs_resume(self):
        self.assertEqual(list(l.ARMS.items()), [('ifeval', (1,)), ('mathif', (-1, 1)), ('pbif', (-1, 1))])
        test = {'abc': ['math/a', '']}
        with patch.object(l.qwen, 'generate_tokens', side_effect=self.generate):
            for _ in range(2):
                l.generate('mathif', self.model, None, self.inputs, test, torch.ones(2), 'abc', 8)
        self.assertEqual(self.calls, [0, -1, 1])
        self.assertFalse(any(layer._forward_hooks for layer in self.model.thinker.model.layers))
        self.assertEqual(l.read(l.answer_path('mathif', 'abc', -1))['response'], '-1')

    def prepare_sweep(self, winner):
        pair = ({}, 1, torch.ones(28, 2))
        with patch.object(sweep, 'fit_pair', return_value=pair):
            sweep.fit(self.model, None, None, ['fit'], 'abc')
        data = dict(q='q', start='neutral', response='ok', scores=self.scores(False))
        write_json(sweep.OUT/'neutral/controls/q.json', dict(data, protocol='abc'))
        dev = sweep.OUT/'neutral/dev/paired.json'
        write_json(dev, {i: {mode: dict(n=128, steered_correct=60 + int(i == winner))
                             for mode in ('strict_prompt', 'loose_prompt')} for i in sweep.LAYERS})
        write_json(sweep.OUT/'neutral/selection.json', dict(layer=winner, dev=digest(dev)))
        folder = sweep.OUT/'neutral/test'
        fit = digest(sweep.OUT/'fit.json')
        write_json(folder/'settings.json', dict(ids=['q'], layers=[winner], fit=fit, start='neutral'))
        write_json(folder/f'L{winner:02d}/q.json', dict(data, layer=winner, fit=fit))
        write_json(folder/'paired.json', {str(winner): dict(strict_prompt=dict(n=1))})
        return dict(fit=['fit'], dev=list(range(128)), test=['q'])

    @staticmethod
    def scores(passed):
        return {mode: dict(prompt=passed, instructions=[True, passed]) for mode in ('strict', 'loose')}

    def test_ifeval_no_refit_only_plus_and_direct_comparison(self):
        groups = self.prepare_sweep(8)
        winner = l.test_setup(groups)
        self.assertEqual(winner, 8)
        with patch.object(sweep, 'verified_clips', return_value={('q', 'neutral'): 'wav'}), \
                patch.object(l.ifeval, 'official_scorer', return_value=None), \
                patch.object(l.qwen, 'prepare_inputs', return_value=self.inputs('q', 'neutral')), \
                patch.object(l.qwen, 'generate_tokens', side_effect=self.generate), \
                patch.object(l, 'instruction_score', return_value=self.scores(True)):
            for _ in range(2):
                l.run_task('ifeval', self.model, None, 'prompt', {'q': {}}, groups, {}, 'abc', winner)
        self.assertEqual(self.calls, [1])
        scores = l.score('ifeval', final=True)
        self.assertEqual(scores['+0 → +1 strict_prompt']['gain_pp'], 100)
        self.assertEqual(scores['+1 → -1 loose_instructions']['gain_pp'], -50)
        self.assertIn('mcnemar_exact_p', scores['+0 → +1 loose_prompt'])
        l.answer_path('ifeval', 'q', -1).unlink()
        self.assertEqual(l.score('ifeval'), {})
        with self.assertRaisesRegex(ValueError, 'Missing'):
            l.score('ifeval', final=True)

    def test_different_winner_selects_same_layer_negative(self):
        groups = self.prepare_sweep(18)
        _, controls = l.ifeval_data(self.model, groups, 'abc', l.test_setup(groups))
        self.assertEqual(set(controls['q']), {0, -1})
        path = sweep.OUT/'fit.pt'
        state = torch.load(path, weights_only=True)
        state['total'][20] += 1
        torch.save(state, path)
        with self.assertRaisesRegex(ValueError, 'Changed IFEval'):
            l.ifeval_data(self.model, groups, 'abc', l.test_setup(groups))

    def test_wrong_winner_rejected(self):
        groups = self.prepare_sweep(8)
        selection = sweep.OUT/'neutral/selection.json'
        write_json(selection, dict(l.read(selection), layer=20))
        with self.assertRaisesRegex(ValueError, 'Saved winner'):
            l.test_setup(groups)

    def test_pbif_separate_orders_and_incomplete_scores(self):
        folder = l.OUT/'pbif'
        items = {'a': ['q', 'tau+1'], 'b': ['q', 'tau-1']}
        write_json(folder/'protocol.json', dict(items=items, orders=list(l.pbif.ORDERS)))
        write_json(folder/'vector.json', dict(protocol=digest(folder/'protocol.json')))
        token = digest(folder/'vector.json')
        for key, (q, order) in items.items():
            for s in (0, -1, 1):
                write_json(l.answer_path('pbif', key, s), dict(protocol=token, key=key, q=q,
                           order=order, strength=s, response='text'))
        def evaluate(task, rows):
            return [dict(constraints=float(r['order']=='tau+1' and r['strength']==-1), all_seven=False)
                    for r in rows]
        with patch.object(l, 'metrics', side_effect=evaluate):
            scores = l.score('pbif')
            self.assertEqual(scores['tau+1 +0 → -1 constraints']['gain_pp'], 100)
            self.assertEqual(scores['tau-1 +0 → -1 constraints']['gain_pp'], 0)
            l.answer_path('pbif', 'a', 1).unlink()
            with self.assertRaisesRegex(ValueError, 'Missing'):
                l.score('pbif', final=True)

    def test_priority_incomplete_reverse_resumes_controls_and_positive(self):
        groups = self.prepare_sweep(8)
        groups['test'].append('new')
        folder = sweep.OUT/'neutral/test'
        settings = l.read(folder/'settings.json')
        write_json(folder/'settings.json', dict(settings, ids=groups['test']))
        (folder/'paired.json').unlink()
        winner = l.test_setup(groups, partial=True)
        with patch.object(sweep, 'verified_clips', return_value={(q, 'neutral'): 'wav' for q in groups['test']}), \
                patch.object(l.ifeval, 'official_scorer', return_value=None), \
                patch.object(l.qwen, 'prepare_inputs', return_value=self.inputs('q', 'neutral')), \
                patch.object(l.qwen, 'generate_tokens', side_effect=self.generate), \
                patch.object(l, 'instruction_score', return_value=self.scores(True)):
            args = ('ifeval', self.model, None, 'prompt', {'q': {}, 'new': {}}, groups, {}, 'abc', winner)
            for _ in range(2):
                l.run_task(*args, partial=True)
            self.assertEqual(self.calls, [1, 0, 1])
            self.assertEqual(sweep.control('new', 'abc')['token_ids'], [7])
            partial = l.score('ifeval', final=True, positive=True)
            self.assertEqual(partial['All available 0 → +1 strict_prompt']['n'], 2)
            self.assertEqual(partial['+1 → -1 strict_prompt']['n'], 1)
            self.assertFalse((l.OUT/'ifeval/paired.json').exists())
            data = l.read(folder/'L08/q.json')
            write_json(folder/'L08/new.json', dict(data, q='new'))
            l.run_task(*args)
            self.assertEqual(self.calls, [1, 0, 1])
            self.assertEqual(l.score('ifeval', final=True)['+1 → -1 strict_prompt']['n'], 2)
