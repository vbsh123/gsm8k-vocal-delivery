import io
import tempfile
import unittest
from contextlib import nullcontext, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import torch

import diffa_ifbench_controls as ctrl
from v2.utils import lock, write_json


class IFBenchControls(unittest.TestCase):
    def test_norm_and_independent_private_seeds(self):
        v = torch.linspace(-2, 3, 4096)
        state = torch.get_rng_state()
        vectors = dict(ctrl.jobs(v))
        self.assertNotIn('replay', vectors)
        self.assertEqual(len(vectors), 10)
        self.assertEqual(len({ctrl.job_spec({}, x)['random_sha256'] for x in vectors.values()}), 10)
        self.assertTrue(torch.equal(torch.get_rng_state(), state))
        for name, vec in vectors.items():
            torch.testing.assert_close(vec.norm(), v.norm())
            self.assertTrue(torch.equal(vec, dict(ctrl.jobs(v))[name]))

    def test_archive_random_resume_and_summary(self):
        records = [dict(question_id=q, style='neutral', order='', prompt=q) for q in ['a', 'b']]
        records = {ctrl.row_id(r):r for r in records}
        metrics = dict(strict_prompt=False, loose_prompt=True)
        archive = {k:dict(metrics, strict_prompt=True) for k in records}
        bank = {q:dict(instruction_id_list=['words:test']) for q in ['a','b']}
        rows = {k:dict(record=r, response='original', metrics=metrics) for k,r in records.items()}
        original = {(e,s):rows for e in ctrl.queue.EMOTIONS for s in (-2,2)}
        spec = dict(model={'budget':1024})
        data = spec, bank, records, 'wav', torch.ones(4096), original, archive
        with (tempfile.TemporaryDirectory() as d, patch.object(ctrl, 'OUT', Path(d)),
              patch.object(ctrl, 'gpu', return_value=nullcontext()),
              patch.object(ctrl, 'SEEDS', (1701,1702)), patch('v2.diffa.Diffa') as ctor,
              patch.object(ctrl.ifbench, 'score', return_value=[metrics, metrics]),
              redirect_stdout(io.StringIO()) as report):
            model = ctor.return_value
            model.settings = spec['model']
            model.generate.return_value = dict(response='text')
            ctrl.evaluate(data)
            self.assertEqual(model.generate.call_count, 4)
            self.assertEqual(model.steer.call_count, 2)
            for call in model.steer.call_args_list:
                self.assertEqual((call.args[0],call.args[2]), (31,-2))
            self.assertIn('Scored 2/2', report.getvalue())
            self.assertIn('archived neutral 2', report.getvalue())
            self.assertFalse((Path(d)/'replay').exists())
            cases = ctrl.queue.read(Path(d)/'changed-prompts.json')
            self.assertEqual(len(cases), 2)
            self.assertEqual(cases[0]['random_count'], 2)
            self.assertTrue(cases[0]['neutral']['strict'])
            ctrl.evaluate(data)
            self.assertEqual(model.generate.call_count, 4)
            scored = Path(d)/'random-1701'/'scores.jsonl'
            scored.write_text(scored.read_text().splitlines()[0]+'\n')
            with self.assertRaisesRegex(ValueError, 'all held-out'):
                ctrl.summary(data)

    def test_replace_only_before_random_generation(self):
        with (tempfile.TemporaryDirectory() as d, patch.object(ctrl, 'OUT', Path(d)),
              patch('sys.argv', ['controls', 'start', '--replace-replay']),
              patch.object(ctrl, 'inputs', return_value=({}, {}, {}, None, torch.ones(4096), {}, {})),
              patch.object(ctrl, 'report_signs'), patch('diffa_multiarith_angry_gap.start') as start,
              patch('diffa_ifeval_active_2k.stop_session') as stop):
            ctrl.main()
            stop.assert_called_once_with(ctrl.OUT, ['-u', str(ctrl.ROOT/'diffa_ifbench_controls.py'), 'run'])
            write_json(ctrl.OUT/'random-1701'/'protocol.json', {})
            ctrl.main()
            self.assertEqual(stop.call_count, 1)
            self.assertEqual(start.call_count, 2)

    def test_validation_before_stopping_and_priority_stays(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            flag = root/'priority.requested'
            flag.touch()
            with (patch.multiple(ctrl.queue, OUT=root, GATE=root/'gate.lock'),
                  patch.multiple(ctrl, OUT=root/'controls', FLAG=flag),
                  patch('diffa_ifeval_active_2k.stop_session') as stop,
                  patch.object(ctrl, 'inputs') as inputs, patch.object(ctrl,'evaluate') as run):
                inputs.side_effect = ValueError('stale scores')
                with self.assertRaises(ValueError):
                    ctrl.worker()
                stop.assert_not_called()
                inputs.side_effect = None

                def observe(_):
                    for path in [root/'start.lock', root/'worker.lock', ctrl.queue.GATE]:
                        with self.assertRaises(BlockingIOError), lock(path):
                            pass
                    self.assertTrue(flag.exists())
                run.side_effect = observe
                ctrl.worker()
                stop.assert_called_once_with(root, ['-u', str(ctrl.ROOT/'diffa_flipped_1k_queue.py'), 'run'])
                self.assertTrue(flag.exists())
                self.assertFalse((root/'completed.json').exists())
                write_json(root/'completed.json', {})
                with self.assertRaises(RuntimeError):
                    ctrl.worker()
                stop.assert_called_once()
