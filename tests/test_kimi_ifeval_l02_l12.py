from contextlib import nullcontext, redirect_stdout
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

import kimi_ifeval_l02_l12 as run


class Layer(torch.nn.Module):
    def forward(self, x):
        return (x,)


class FollowupTests(unittest.TestCase):
    def test_trigger_only_for_tie_or_loss_on_angry_strict(self):
        with patch.object(run.full, 'complete', return_value=False):
            with self.assertRaises(RuntimeError):
                run.eligible()
        for count in [72, 73, 74]:
            stats = dict(pairs=254, baseline_correct=73, steered_correct=count)
            with (patch.object(run.full, 'complete', return_value=True),
                  patch.object(run, 'read', return_value={'results': {'angry strict_prompt': stats}}),
                  patch.object(run, 'lock', return_value=nullcontext()), patch.object(run, 'summary'),
                  patch.object(run.subprocess, 'run') as launch, patch.dict(run.os.environ)):
                run.worker()
                self.assertEqual(launch.call_count, int(count <= 73))

    def test_hooks_resume_and_paired_scores(self):
        class Model:
            settings = {}
            layers = [Layer() for _ in range(28)]
            calls = []

            def generate(self):
                x = torch.zeros(1, 1, 3584)
                self.calls.append(tuple(layer(x)[0][0, -1, 0].item() for layer in self.layers))
                return {'response': 'pass'}

        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            base = folder / 'base'
            out = folder / 'out'
            r = dict(question_id='q1', style='neutral', order='')
            key = run.row_id(r)
            run.write_json(folder / 'plan.json', dict(bank={}))
            run.write_json(base / 'protocol.json', {})
            ref = run.digest(base / 'protocol.json')
            for arm in ('neutral', 'angry'):
                run.write_json(base / 'answers' / arm / (key+'.json'),
                               dict(protocol=ref, key=key, arm=arm, response='fail'))
            v = torch.zeros(28, 3584)
            v[2], v[12] = 3, 7
            torch.save(v, folder / 'vectors.pt')
            spec = dict(test=['q1'], frozen_angry=run.digest(folder / 'vectors.pt'), model={})

            def scorer(cache, bank, rows):
                return [dict(strict_prompt=row['response']=='pass', loose_prompt=True) for row in rows]

            with (patch.object(run, 'BASE', base), patch.object(run, 'OUT', out),
                  patch.object(run, 'SOURCE', folder), patch.object(run.short, 'OUT', folder),
                  patch.object(run.full, 'prepare', return_value=(spec, {('q1','','neutral'): dict(record=r)})),
                  patch.object(run, 'gpu', return_value=nullcontext()),
                  patch.object(run.aligned, 'Kimi', return_value=Model()) as load,
                  patch.object(run.aligned, 'checked_input', return_value=()),
                  patch.object(run, 'eligible', return_value=True),
                  patch.object(run.ifeval, 'score', side_effect=scorer), redirect_stdout(io.StringIO())):
                run.generate()
                run.generate()
                load.assert_called_once_with(1024)
                self.assertEqual([(c[2], c[12]) for c in Model.calls], [(6, 0), (3, 7), (6, 14)])
                self.assertFalse(any(layer._forward_hooks for layer in Model.layers))
                saved = out / 'answers/L02-x2' / (key+'.json')
                saved.rename(folder / 'missing')
                with self.assertRaises(RuntimeError):
                    run.summary(final=True)
                run.generate()
                self.assertEqual(len(Model.calls), 4)
                run.summary(final=True)
                results = run.read(out / 'paired.json')['results']
                self.assertEqual(len(results), 12)
                self.assertEqual(results['strict_prompt L02+L12-x2 vs L12-x2']['wins'], 1)

    def test_pilot_overlap_uses_changed_neutral_replay(self):
        with TemporaryDirectory() as tmp, patch.object(run.short, 'OUT', Path(tmp)):
            ids = ['a', 'b', 'c']
            run.write_json(Path(tmp) / 'protocol.json', dict(dev=ids, target='angry', strength=2,
                           budget=1024, archive='hash', audio_manifest='hash'))
            archive = {q: dict(neutral=[False, False, 'old'], angry=[True]) for q in ids}
            for q in ids:
                text = 'pass' if q == 'c' else 'fail'
                run.write_json(Path(tmp) / 'replay' / f'{q}.json',
                               dict(q=q, response=text, sha256=run.hashlib.sha256(text.encode()).hexdigest()))
                for layer in [2,12]:
                    run.write_json(Path(tmp) / 'answers' / f'L{layer:02}' / f'{q}.json',
                                   dict(q=q, layer=layer, response='fail' if q=='b' and layer==2 else 'pass'))
            log = io.StringIO()
            with (patch.object(run.aligned, 'partition', return_value={'dev': ids}),
                  patch.object(run, 'digest', return_value='hash'),
                  patch.object(run.short, 'archived', return_value=dict(dev=archive, ifeval=dict(bank={}))),
                  patch.object(run.ifeval, 'score', side_effect=lambda c,b,rows:
                               [dict(strict_prompt=r['response']=='pass') for r in rows]), redirect_stdout(log)):
                run.overlap()
            self.assertIn('L02 only 0, L12 only 1, both 1, union 2', log.getvalue())
