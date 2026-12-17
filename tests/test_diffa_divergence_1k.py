from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import torch

import diffa_divergence_1k as run
from v2.benchmarks import pbif
from v2.utils import digest, lock, write_json


class DivergenceQueueTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        for obj, attr, path in [(run, 'OUT', self.base / 'divergence'),
                                (run.pilot, 'OUT', self.base / 'pilot'),
                                (run.queue, 'OUT', self.base), (run.queue, 'GATE', self.base / 'gate'),
                                (run.combined, 'OUT', self.base / 'livebench')]:
            p = patch.object(obj, attr, path)
            p.start()
            self.addCleanup(p.stop)

    def test_grid_and_existing_ifeval(self):
        self.assertEqual(len(set(run.JOBS)), 16)
        self.assertEqual(run.JOBS[:4], [(t, 'angry') for t in ('ifeval', 'mathif', 'pbif', 'livebench')])
        self.assertEqual(run.folder(*run.PILOT), run.pilot.OUT)
        self.assertEqual(len({run.folder(*job) for job in run.JOBS}), 16)
        total = sum(run.SIZES[t][1] * (2 if t == 'pbif' else 1) for t, e in run.JOBS if (t, e) != run.PILOT)
        self.assertEqual(total, 2845)

    def pbif(self):
        records, scores = {}, {}
        split = dict(collection_ids=['fit/1', 'fit/2'], test_ids=['test/1'])
        for q in split['collection_ids'] + split['test_ids']:
            for order in pbif.ORDERS:
                for style in ['neutral', 'sad']:
                    r = dict(question_id=q, order=order, style=style, prompt=q + order)
                    records[q, order, style] = r
                    scores[run.row_id(r)] = dict(all_seven=False, constraints=0., instructions=[False]*7)
        write_json(self.base / 'plan.json', {})
        return run.Cohort('pbif', self.base, {'bank': {}}, {}, dict(split=split, scores=scores),
                          {'neutral': 'n', 'sad': 's'}, records, pbif.ORDERS, 'hash')

    def test_fit_equal_weight_per_request_and_resume_scores_both_orders(self):
        data = self.pbif()
        model = MagicMock()
        model.generate.return_value = dict(response='yes')
        events = [dict(step=None, delta=None) if v is None else dict(step=1, delta=torch.full((4096,), v))
                  for v in [1., 3., None, 6.]]
        with patch.object(run.pilot, 'measure', side_effect=events) as measure:
            for _ in range(2):
                run.generate(model, None, data, 'sad')
            self.assertEqual(measure.call_count, 4)
            self.assertTrue(all(c.args[-1] == 'sad' for c in measure.call_args_list))
        layer, vec, strength = model.steer.call_args.args
        self.assertEqual((layer, strength), (31, 1.))
        self.assertTrue(torch.equal(vec, torch.full((4096,), 4.)))
        self.assertEqual(model.generate.call_count, 2)
        self.assertEqual([c.args for c in model.generate.call_args_list], [('n', 'test/1'+o) for o in pbif.ORDERS])
        new = dict(all_seven=True, constraints=1., instructions=[True]*7)
        old = dict(all_seven=False, constraints=0., instructions=[False]*7)
        with patch.object(run, 'original', return_value={run.row_id(r): 'old' for r in data.rows('test_ids')}), \
                patch.object(pbif, 'score', return_value=[new, old, old, new]):
            result = run.score(data, 'sad', final=True)
            gains = {r['order']: r['gain_pp'] for r in result['vs_original_x1'] if r['metric'] == 'constraints'}
            self.assertEqual(gains, {'tau+1': 100, 'tau-1': -100})
            self.assertTrue(run.complete(data, 'sad'))
            (run.folder('pbif', 'sad') / 'direction.pt').write_bytes(b'changed')
            self.assertFalse(run.complete(data, 'sad'))
            with self.assertRaisesRegex(ValueError, 'Incompatible answer'):
                run.score(data, 'sad')

    def test_completed_pilot_is_not_regenerated(self):
        data = self.pbif()
        data.task = 'ifeval'
        root = run.pilot.OUT
        root.mkdir()
        (root / 'direction.pt').write_bytes(b'v')
        (root / 'scores.jsonl').write_text('scored')
        write_json(root / 'paired-summary.json', dict(answers=2, protocol='pilot', vector=digest(root/'direction.pt')))
        for r in data.rows('test_ids'):
            write_json(root / 'answers' / (run.row_id(r) + '.json'), {})
        with patch.object(run.pilot, 'prepare', return_value=(None, 'pilot')):
            self.assertTrue(run.complete(data, 'angry'))

    def test_preflight_before_stop_and_no_resume(self):
        decoder = SimpleNamespace(get_transfer_index_dynamic=lambda: None)
        flag = self.base / 'priority.requested'
        flag.touch()
        model = MagicMock(settings={})
        with (patch.dict('sys.modules', {'src.fast_dllm': SimpleNamespace(diffa_generate=decoder)}),
              patch.object(run, 'cohort', return_value=self.pbif()),
              patch.object(run, 'JOBS', [run.PILOT, ('pbif', 'angry')]),
              patch.object(run.pilot, 'stop_session', return_value=True) as stop,
              patch.object(run.combined, 'launch') as restart,
              patch.object(run, 'complete', side_effect=[True, False, True, False, True]),
              patch.object(run, 'child', side_effect=ValueError('bad scorer')) as child,
              patch.object(run, 'gpu', return_value=nullcontext()),
              patch.object(run, 'Diffa', return_value=model),
              patch.object(run, 'generate') as generate):
            with self.assertRaisesRegex(ValueError, 'bad scorer'):
                run.worker()
            stop.assert_not_called()
            child.side_effect = None
            def active(*args):
                with self.assertRaises(BlockingIOError), lock(run.queue.GATE):
                    pass
            generate.side_effect = active
            run.worker()
            generate.assert_called_once()
            stop.assert_called_once_with(run.combined.OUT, ['-u', str(run.ROOT / 'diffa_livebench_steering.py'), 'run'])
            restart.assert_not_called()
            self.assertTrue(flag.is_file())


if __name__ == '__main__':
    unittest.main()
