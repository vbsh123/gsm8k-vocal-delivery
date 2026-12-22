from contextlib import ExitStack, nullcontext, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch

import qwen25_refit as refit
from qwen25_refit import base, digest, read


class Refit(unittest.TestCase):
    def setUp(self):
        ctx = ExitStack()
        self.addCleanup(ctx.close)
        tmp = Path(ctx.enter_context(TemporaryDirectory()))
        ctx.enter_context(patch.object(base, 'OUT', tmp/'old'))
        ctx.enter_context(patch.object(refit, 'OUT', tmp/'new'))
        ctx.enter_context(redirect_stdout(StringIO()))
        self.bank, self.groups, _ = base.plan()
        path = base.OUT/'protocol.json'
        base.write_json(path, base.protocol(self.groups, torch.__version__))
        self.parent = digest(path)
        self.model = NS(thinker=NS(config=NS(text_config=NS(hidden_size=2)), model=NS(layers=list(range(28)))),
                        device='cpu')
        with patch.object(base, 'fit_pair', side_effect=self.pair):
            base.fit(self.model, None, None, self.groups['fit'], self.parent)
        for q in self.groups['test']:
            base.write_json(base.OUT/'neutral/controls'/f'{q}.json',
                            dict(protocol=self.parent, start='neutral', q=q, scores=self.scores(False)))

    def pair(self, model, processor, inputs, q):
        if q in (self.groups['fit'][0], self.groups['dev'][0]):
            return {}, None, None
        return {}, 1, torch.full((28, 2), 1. if q in self.groups['fit'] else 3.)

    @staticmethod
    def scores(value):
        return {m: dict(prompt=value, instructions=[value]) for m in ('strict', 'loose')}

    def test_extend_and_resume_equal_to_fresh_fit(self):
        original = {p: digest(p) for p in base.OUT.rglob('*') if p.is_file()}
        parent, receipt, fit = refit.prepare(self.groups)
        self.assertEqual(parent, self.parent)
        self.assertEqual(fit, self.groups['fit'] + self.groups['dev'])
        self.assertEqual(read(refit.OUT/'protocol.json')['groups']['test'], self.groups['test'])
        calls = []

        def interrupted(*args):
            if len(calls) == 7:
                raise KeyboardInterrupt
            calls.append(args[-1])
            return self.pair(*args)

        with patch.object(base, 'fit_pair', side_effect=interrupted), self.assertRaises(KeyboardInterrupt):
            base.fit(self.model, None, None, fit, receipt, out=refit.OUT)
        self.assertEqual(calls, self.groups['dev'][:7])
        refit.prepare(self.groups)
        with patch.object(base, 'fit_pair', side_effect=self.pair) as paired:
            continued = base.fit(self.model, None, None, fit, receipt, out=refit.OUT)
            self.assertEqual([c.args[-1] for c in paired.call_args_list], self.groups['dev'][7:])
            fresh = base.fit(self.model, None, None, fit, receipt, out=refit.OUT/'fresh')
        self.assertTrue(torch.equal(continued, fresh))
        self.assertEqual(read(refit.OUT/'fit.json')['pairs'], 252)
        self.assertEqual(original, {p: digest(p) for p in original})

    def test_all_layers_including_previous_winner_and_no_old_edits(self):
        original_sweep = base.sweep
        block = base.OUT/'neutral/test/L08'/f"{self.groups['test'][0]}.json"
        base.write_json(block, {'old': True})
        with (patch.object(refit, 'clips', return_value={(self.groups['test'][0], 'neutral'): 'wav'}),
              patch.object(base.ifeval, 'official_scorer', return_value=None),
              patch.object(refit, 'gpu', side_effect=nullcontext),
              patch.object(refit, 'seed'),
              patch.object(base.qwen, 'load_model', return_value=(self.model, NS(apply_chat_template=lambda *a, **k: 'p'))),
              patch.object(base, 'fit_pair', side_effect=self.pair),
              patch.object(base, 'sweep') as sweep,
              patch.object(base.qwen, 'prepare_inputs', return_value=None),
              patch.object(base.old, 'audio_mask', return_value=None),
              patch.object(base.old, 'edit', side_effect=lambda *a, **kw: nullcontext()) as edit,
              patch.object(base.qwen, 'generate_tokens', return_value=('ok', [1])) as gen,
              patch.object(base, 'instruction_score', return_value=self.scores(True)),
              patch.object(refit, 'pause_old_sweeps') as pause):
            refit.run('refit-prepare')
            pause.assert_called_once()
            gen.assert_not_called()
            args = {}
            def sample(*a, **kw):
                args['test'], args['layers'] = a[-2:]
                return original_sweep(*a[:-2], a[-2][:1], a[-1], **kw)
            sweep.side_effect = sample
            refit.run('refit')
            self.assertEqual(args['test'], self.groups['test'])
            self.assertEqual(args['layers'], tuple(range(28)))
            self.assertEqual(gen.call_count, 28)
            self.assertEqual([c.args[0] for c in edit.call_args_list], list(range(28)))
            self.assertTrue(all(c.kwargs['strength'] == -1 for c in edit.call_args_list))
            self.assertEqual(read(block), {'old': True})
            self.assertEqual(len(read(refit.OUT/'neutral/test/paired.json')), 28)

    def test_missing_control_stops_before_handoff(self):
        (base.OUT/'neutral/controls'/f"{self.groups['test'][0]}.json").unlink()
        with patch.object(refit, 'pause_old_sweeps') as pause, self.assertRaisesRegex(ValueError, 'Missing original'):
            refit.run('refit-prepare')
        pause.assert_not_called()
