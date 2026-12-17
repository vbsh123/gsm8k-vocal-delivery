import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

import diffa_ifeval_divergence as run


class Layer(torch.nn.Module):
    def forward(self, x):
        return x, None


class Trace:
    budget = 4

    def __init__(self, change=None, timing=False):
        self.change = change
        self.timing = timing
        self.layers = {31: Layer()}
        self.decoder = SimpleNamespace(get_transfer_index_dynamic=self.select)

    def select(self, logits, temperature, remasking, mask, x):
        return logits

    def generate(self, path, prompt):
        angry = path == 'a'
        offset = 3 if angry else 1
        x = torch.zeros((1, offset + self.budget), dtype=torch.long)
        for step in (1, 2):
            eligible = torch.zeros_like(x, dtype=torch.bool)
            eligible[0, offset:offset+3] = True
            eligible &= x == 0
            chosen = torch.zeros_like(eligible)
            chosen[0, offset + (1 if step == 1 and angry and self.timing else step-1)] = True
            ids = torch.ones_like(x)
            if angry:
                ids[0, -1] = 99  # Future block. Must never trigger divergence.
                if self.change == step:
                    ids[0, -2:] = 7
                    ids[0, -3] = 8
            h = torch.zeros((*x.shape, 2))
            if angry:
                h[0, -4:, :] = torch.tensor([[91, 99], [2, 4], [4, 6], [90, 90]])
            self.layers[31](h)
            ids, selected = self.decoder.get_transfer_index_dynamic((ids, chosen), 0, '', eligible, x)
            x[selected] = ids[selected]


class DivergenceTests(unittest.TestCase):
    def measure(self, **kwargs):
        backend = Trace(**kwargs)
        result = run.measure(backend, backend.decoder, {'neutral': 'n', 'angry': 'a'}, 'prompt')
        self.assertEqual(backend.decoder.get_transfer_index_dynamic, backend.select)
        self.assertFalse(backend.layers[31]._forward_hooks)
        return result

    def test_first_forward_only_eligible_sites_even_when_not_committed(self):
        r = self.measure(change=1)
        self.assertEqual(r['step'], 1)
        self.assertEqual(r['positions'], [1, 2])
        self.assertEqual(r['neutral_commits'], [0])
        self.assertEqual(r['angry'], [8, 7])
        self.assertEqual(r['delta'].tolist(), [3, 5])

    def test_equal_proposals_with_different_commit_timing(self):
        r = self.measure(change=2, timing=True)
        self.assertEqual(r['step'], 2)
        self.assertEqual(r['timing_changes'], 1)
        self.assertEqual(r['delta'].tolist(), [3, 5])

    def test_no_difference(self):
        self.assertIsNone(self.measure(timing=True)['delta'])

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.out = self.root / 'pilot'
        self.out.mkdir()
        for obj, key, value in [(run, 'OUT', self.out), (run.queue, 'OUT', self.root),
                                (run.queue, 'GATE', self.root / 'gate'),
                                (run.combined, 'OUT', self.root / 'livebench')]:
            p = patch.object(obj, key, value)
            p.start()
            self.addCleanup(p.stop)

    def test_equal_weight_per_divergent_question_and_resume(self):
        questions = ['a', 'b', 'c']
        args = (None, None, {}, {(q, 'neutral'): {'prompt': q} for q in questions}, questions, 'hash')
        events = [dict(step=1, positions=[1, 2], delta=torch.ones(4096)),
                  dict(step=None, positions=[], delta=None),
                  dict(step=4, positions=[2], delta=torch.full((4096,), 5.))]
        with patch.object(run, 'measure', side_effect=events) as measure:
            for _ in range(2):
                self.assertTrue(torch.equal(run.collect(*args), torch.full((4096,), 3.)))
            self.assertEqual(measure.call_count, 3)
            with self.assertRaisesRegex(ValueError, 'Incompatible'):
                run.collect(*args[:-1], 'other')

    def test_report_pairs_with_same_prompt_and_checks_vector(self):
        q = 'ifeval_21'
        r = dict(question_id=q, style='neutral', order='')
        a = dict(r, style='angry')
        records = {(q, 'neutral'): r, (q, 'angry'): a}
        fail = dict(strict_prompt=False, loose_prompt=False)
        passed = dict(strict_prompt=True, loose_prompt=True)
        ref = dict(split=dict(test_ids=[q]), scores={run.row_id(r): fail, run.row_id(a): passed})
        (self.out / 'direction.pt').write_bytes(b'vector')
        path = self.out / 'answers' / (run.row_id(r) + '.json')
        run.write_json(path, dict(protocol='receipt', record=r, response='answer',
                                  vector=run.digest(self.out / 'direction.pt')))
        with patch.object(run, 'prepare', return_value=({'bank': {}}, {}, ref, {}, records, 'receipt')), \
                patch.object(run, 'original_scores', return_value={'pending': fail, q: passed}) as archive, \
                patch.object(run.ifeval, 'score', return_value=[passed]), patch('builtins.print') as printed:
            run.report()
            text = str(printed.call_args_list)
            for metric in ('strict_prompt', 'loose_prompt'):
                for method in ('original', 'divergence'):
                    self.assertIn(f'{metric} neutral → {method} ×1: 0.0% → 100.0% '
                                  '(+100.00 pp), 1 rescued / 0 broken', text)
                self.assertIn(f'{metric} original ×1 → divergence ×1: 100.0% → 100.0% '
                              '(+0.00 pp), 0 rescued / 0 broken', text)
            archive.return_value = {}
            printed.reset_mock()
            run.report()
            self.assertNotIn('neutral → original', str(printed.call_args_list))
            self.assertIn('neutral → divergence', str(printed.call_args_list))
            (self.out / 'direction.pt').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'Incompatible answer'):
                run.report()

    def test_resume_after_failure(self):
        with patch.object(run, 'stop_session', return_value=True) as stop, \
                patch.object(run.combined, 'launch') as launch:
            with self.assertRaisesRegex(RuntimeError, 'failed'):
                with run.priority():
                    self.assertTrue((self.root / 'priority.requested').exists())
                    with self.assertRaises(BlockingIOError), run.lock(run.queue.GATE):
                        pass
                    raise RuntimeError('failed')
            self.assertEqual(stop.call_count, 1)
            launch.assert_called_once_with(skip_ifbench=True)
            self.assertFalse((self.out / 'resume-1k').exists())

    def test_no_queue_to_restart(self):
        with patch.object(run, 'stop_session', return_value=False), patch.object(run.combined, 'launch') as launch:
            with run.priority():
                pass
            launch.assert_not_called()
            self.assertFalse((self.root / 'priority.requested').exists())


if __name__ == '__main__':
    unittest.main()
