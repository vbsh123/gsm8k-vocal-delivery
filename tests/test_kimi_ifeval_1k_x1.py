import io
from contextlib import redirect_stdout, nullcontext
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

import kimi_ifeval_1k_x1 as job
from v2.utils import lock, write_json


class FollowupTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.ids = ['a', 'b']
        self.spec = dict(splits=dict(test=self.ids))
        self.original_plan = job.plan
        self.plan = self.spec, {}, 'receipt', 'selected'
        for ctx in [patch.object(job.sweep, 'OUT', self.root), patch.object(job, 'plan', return_value=self.plan),
                    patch.object(job.sweep.overnight, 'HANDOFF', self.root), redirect_stdout(io.StringIO())]:
            ctx.__enter__()
            self.addCleanup(ctx.__exit__, None, None, None)

    def complete(self):
        x2 = job.sweep.layer_plan('divergence-all-x2')
        for q in self.ids:
            for s in job.sweep.STYLES:
                write_json(self.root / 'test' / s / f'{q}.json',
                           dict(protocol='selected', arm=s, q=q, response=f'{q}-{s}'))
        write_json(self.root / 'test/paired.json', dict(
            protocol='selected', arms=x2, ids=self.ids,
            metrics={arm: [True, False] for arm in (*job.sweep.STYLES, *x2)}))

    def test_control_reuse_and_resume(self):
        self.complete()
        self.assertEqual(list(job.ARMS.values()), [['all', n, 1] for n in [12, 9] +
                         [i for i in range(28) if i not in (12, 9)]])
        folder = self.root / 'test'
        before = {p:p.read_bytes() for p in folder.rglob('*.json')}
        first = job.prepare_followup(self.ids, 'selected')
        self.assertEqual(first, job.prepare_followup(self.ids, 'selected'))
        for q in self.ids:
            for s in job.sweep.STYLES:
                r = job.sweep.fit.read(self.root / job.SPLIT / s / f'{q}.json')
                self.assertEqual((r['response'], r['protocol']), (f'{q}-{s}', first))
        self.assertEqual(before, {p:p.read_bytes() for p in folder.rglob('*.json')})
        with self.assertRaises(ValueError):
            job.prepare_followup(self.ids[::-1], 'selected')
        with self.assertRaises(ValueError):
            job.prepare_followup(self.ids, 'changed')

    def test_generate_only_missing_edits_and_score(self):
        import torch
        from test_kimi_ifeval_1k_sweep import Decoder
        self.complete()
        x2 = self.root / 'test/paired.json'
        data = job.sweep.fit.read(x2)
        data['results'] = {a: {m: dict(gain_pp=0) for m in job.sweep.overnight.METRICS}
                           for a in data['arms']}
        write_json(x2, data)
        self.spec.update(model={'budget': 1024})
        self.spec['splits']['fit'] = ['fit']
        self.plan[1].update({(q, 'neutral'): ('neutral', (0, 2)) for q in self.ids})
        model = Decoder()
        model.settings = self.spec['model']
        bank = dict(protocol='receipt', ids=['fit'], vectors=torch.tensor(
            [[0., -10., 10., 0., 0.]]).repeat(28, 1))
        write_json(self.root / 'plan.json', dict(bank={}))
        def scorer(cache, bank, rows):
            return [dict.fromkeys(job.sweep.overnight.METRICS, '2' in row['response']) for row in rows]
        for ctx in [patch.object(job.sweep.overnight, 'tensor', return_value=bank),
                    patch.object(job.sweep, 'checked_inputs', side_effect=lambda x: x),
                    patch.object(job, 'gpu', nullcontext), patch.object(job.sweep.fit, 'Kimi', return_value=model),
                    patch.object(job.sweep.fit, 'SOURCE', self.root),
                    patch.object(job.sweep.fit.ifeval, 'score', scorer)]:
            ctx.__enter__()
            self.addCleanup(ctx.__exit__, None, None, None)
        job.generate()
        self.assertEqual(len(model.calls), 56)
        folder = self.root / job.SPLIT
        (folder / 'divergence-all-L22-x1/a.json').unlink()
        model.calls.clear()
        job.generate()
        self.assertEqual(model.calls, [(1024, 'neutral', (0, 2))])
        job.summary(final=True)
        self.assertEqual(len(job.sweep.fit.read(folder / 'paired.json')['results']), 28)
        write_json(x2, dict(data, changed=True))
        with self.assertRaisesRegex(ValueError, 'changed'):
            job.summary(final=True)

    def test_waits_until_original_worker_releases_lock(self):
        attempted = threading.Event()
        def acquire(path, wait=False):
            if path.name == 'worker.lock':
                attempted.set()
            return lock(path, wait=wait)
        with patch.object(job, 'lock', side_effect=acquire), patch.object(job.subprocess, 'run') as run, \
                patch.object(job, 'summary') as score:
            with lock(self.root / 'worker.lock'):
                worker = threading.Thread(target=job.worker, daemon=True)
                worker.start()
                self.assertTrue(attempted.wait(5))
                self.complete()
                run.assert_not_called()
            worker.join(5)
            self.assertFalse(worker.is_alive())
            run.assert_called_once()
            self.assertEqual(run.call_args.args[0][-1], 'generate')
            score.assert_called_once_with(final=True)

    def test_failure_does_not_launch_or_replace_selection(self):
        with patch.object(job.subprocess, 'run') as run:
            with self.assertRaisesRegex(RuntimeError, 'did not finish'):
                job.worker()
            run.assert_not_called()
        with patch.object(job.sweep, 'prepare', return_value=self.plan[:3]), \
                patch.object(job.sweep, 'selection', return_value=({}, dict(winner='divergence-first-x2'))):
            with self.assertRaisesRegex(ValueError, 'winner'):
                self.original_plan()

    def test_duplicate_start(self):
        with patch.object(job, 'SCORER', Path(__file__)), patch.object(job, 'KIMI_PYTHON', Path(__file__)), \
                patch.object(job.subprocess, 'Popen') as launch:
            with lock(self.root / 'worker.lock'):
                with lock(self.root / job.SPLIT / 'worker.lock'):
                    job.start()
                    launch.assert_not_called()
                job.start()
                launch.assert_called_once()
            with self.assertRaisesRegex(RuntimeError, 'did not finish'):
                job.start()
            launch.assert_called_once()


if __name__ == '__main__':
    unittest.main()
