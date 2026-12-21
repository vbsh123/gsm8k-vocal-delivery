from contextlib import redirect_stdout
import io
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import voxtral_pbif_reverse as p
import voxtral_reverse as r
import voxtral_screen as v


class WrittenPBIF(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        out = Path(folder.name)
        for obj, name, path in [(v, 'OUT', out), (r, 'OUT', out/'reverse'),
                                (r, 'DEV', out/'reverse/written/dev'), (p, 'OUT', out/'reverse/pbif')]:
            mock = patch.object(obj, name, path)
            mock.start()
            self.addCleanup(mock.stop)
        v.write_json(r.OUT/'protocol.json', r.plan()[2])
        scores = {i: {metric: dict(n=128, steered_correct=50 + int(i == 9))
                      for metric in ('strict_prompt', 'loose_prompt')} for i in r.LAYERS}
        v.write_json(r.DEV/'paired.json', scores)
        v.write_json(r.OUT/'selection.json', dict(layer=9, dev=v.digest(r.DEV/'paired.json')))

    def test_rejects_missing_or_inconsistent_selection(self):
        v.write_json(r.OUT/'selection.json', dict(layer=3, dev=v.digest(r.DEV/'paired.json')))
        with self.assertRaisesRegex(ValueError, 'disagrees'):
            p.winner()
        (r.OUT/'selection.json').unlink()
        with self.assertRaisesRegex(ValueError, 'Finish'):
            p.winner()

    def test_pair_orders_and_carriers(self):
        bank, job, settings = p.plan()
        self.assertEqual((settings['layer'], settings['strength']), (9, -1))
        groups = [{key.split('/')[0] for key in settings[part]} for part in ('fit', 'test')]
        self.assertEqual(list(map(len, groups)), [99, 99])
        self.assertFalse(groups[0] & groups[1])
        self.assertEqual(groups[0] | groups[1], set(bank))
        for key in settings['fit'] + settings['test']:
            q, order = key.split('/')
            for style in v.STYLES:
                j = job(key, style)
                self.assertEqual(j['prompt'], bank[q]['prompts'][order])
                self.assertEqual(j['clip'], f'written/{style}.wav')
        for j in v.plan()[1]:
            if j['task'] == 'pbif':
                self.assertEqual(j, job(j['q']+'/'+j['order'], j['style']))

    def test_only_winning_layer_on_neutral_and_resume(self):
        import torch
        bank, job, settings = p.plan()
        settings['fit'] = settings['fit'][:2]
        settings['test'] = settings['test'][:4]
        model = SimpleNamespace(language_model=SimpleNamespace(model=SimpleNamespace(layers=r.LAYERS)),
                                config=SimpleNamespace(text_config=SimpleNamespace(hidden_size=1)),
                                device='cpu', dtype=torch.float32)
        v.write_json(p.OUT/'protocol.json', settings)
        delta = torch.arange(1., 31.).view(-1, 1)
        def score(cache, bank, rows):
            return [dict(constraints=float(rows[0]['response']), all_seven=False)]
        with (patch.object(v, 'inputs', return_value=torch.zeros(1)) as inputs,
              patch.object(v, 'generate_batch', return_value=dict(response='0', output_tokens=1)) as base,
              patch.object(r, 'first_difference', return_value=(2, [2, 3], delta)) as capture,
              patch.object(r, 'reverse', return_value=dict(response='0.5', output_tokens=1)) as edit,
              patch.object(v.pbif, 'score', side_effect=score), redirect_stdout(io.StringIO())):
            for _ in range(2):
                p.evaluate(model, None, bank, job, settings)
            self.assertEqual((capture.call_count, base.call_count, edit.call_count), (2, 4, 4))
            self.assertTrue(all(call.args[1]['style'] == 'neutral' for call in inputs.call_args_list[4:]))
            self.assertTrue(all(call.args[3:] == (9, 10.) for call in edit.call_args_list))
            self.assertFalse((r.OUT/'fit.pt').exists())
            results = p.read(p.OUT/'paired.json')['results']
            for order in v.pbif.ORDERS:
                self.assertEqual(results[order+' constraints']['gain_pp'], 50.)
                self.assertEqual(results[order+' all_seven']['n'], 2)
