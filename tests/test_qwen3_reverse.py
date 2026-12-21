from contextlib import redirect_stdout
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import qwen3_reverse as r

try:
    import torch
except ImportError:
    torch = None


class ReverseSweep(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for obj, name, val in [(r.natural, 'OUT', self.root), (r, 'OUT', self.root/'reverse'),
                               (r.o, 'OUT', self.root), (r, 'LAYERS', (0, 1))]:
            p = patch.object(obj, name, val)
            p.start()
            self.addCleanup(p.stop)

    def test_split_and_saved_controls(self):
        bank, hashes, ids = r.o.plan()
        r.o.write_json(self.root/'protocol.json', r.natural.protocol(ids, 'nf4'))
        _, _, groups, mode = r.plan()
        self.assertEqual([len(groups[k]) for k in ('fit', 'dev', 'test')], [126, 128, 254])
        old = r.partition(r.read(r.SPLIT))
        self.assertTrue(set(old['dev']) < set(groups['dev']))
        self.assertEqual(old['test'], groups['test'])
        self.assertEqual(len(set(sum(groups.values(), []))), 508)
        self.assertEqual(groups, r.plan()[2])
        self.assertEqual(mode, 'nf4')
        q = groups['fit'][0]
        with self.assertRaisesRegex(ValueError, 'Incomplete spoken'):
            r.controls(bank, hashes, {'fit': [q]}, mode)
        for rec, path, _ in r.o.records(bank, hashes, [q], ('spoken',)):
            if rec['style'] in r.STYLES:
                r.o.write_json(path, dict(record=rec, token_ids=[5, r.natural.STOP[0]], scores={}))
        rows, _ = r.controls(bank, hashes, {'fit': [q]}, mode)
        self.assertEqual(len(rows), 2)
        rows[q, 'neutral']['token_ids'][0] = 7
        r.o.write_json(r.o.result_path(q, 'neutral', 'spoken'), rows[q, 'neutral'])
        with self.assertRaisesRegex(ValueError, 'Saved settings'):
            r.controls(bank, hashes, {'fit': [q]}, mode)

    def test_legacy_worker_blocks_duplicate_sweep(self):
        from types import SimpleNamespace
        _, _, ids = r.o.plan()
        r.o.write_json(self.root/'protocol.json', r.natural.protocol(ids, 'nf4'))
        deps = self.root/'packages-v1'
        deps.mkdir()
        (deps/'nf4.ready').touch()
        with r.o.lock(self.root/'reverse-spoken/worker.lock'), redirect_stdout(io.StringIO()), \
                patch.object(r.subprocess, 'Popen') as launch, self.assertRaisesRegex(SystemExit, '64-prompt'):
            r.start(SimpleNamespace(input='neutral', all_test=False))
        launch.assert_not_called()

    def test_first_difference_includes_stop(self):
        stop = r.natural.STOP[0]
        self.assertEqual(r.first_difference([stop], [3, stop]), 0)
        self.assertEqual(r.first_difference([3, stop], [3, 4, stop]), 1)
        self.assertIsNone(r.first_difference([3, stop], [3, stop]))
        with self.assertRaises(ValueError):
            r.first_difference([3], [3, 4])

    def test_dev_ranking(self):
        def result(a, b):
            return {f'{m}_prompt': dict(n=128, steered_correct=x)
                    for m, x in [('strict', a), ('loose', b)]}
        with self.assertRaises(ValueError):
            r.select({0: result(1, 2)}, 128)
        self.assertEqual(r.select({0: result(3, 3), 1: result(2, 5)}, 128), 0)
        self.assertEqual(r.select({0: result(3, 3), 1: result(3, 5)}, 128), 1)

    @unittest.skipIf(torch is None, 'torch required')
    def test_fit_sign_identical_exclusion_and_resume(self):
        from types import SimpleNamespace as NS
        model = NS(config=NS(text_config=NS(hidden_size=3)))
        rows = {(q, s): dict(token_ids=[5, i if q == 'changed' else 0], value=2*i)
                for q in ('changed', 'same') for i, s in enumerate(r.STYLES)}
        def capture(model, processor, row, idx):
            self.assertEqual(idx, 1)
            return torch.full((2, 3), float(row['value']))
        with patch.object(r, 'replay', side_effect=capture) as replay, redirect_stdout(io.StringIO()):
            for _ in range(2):
                v = r.fit(model, None, ['changed', 'same'], rows, 'receipt')
                self.assertTrue(torch.all(v == 2))
            self.assertEqual(replay.call_count, 2)
        self.assertEqual(r.read(r.OUT/'fit.json')['steps'], [2, None])

    @unittest.skipIf(torch is None, 'torch required')
    def test_edit_only_last_position_and_cleanup(self):
        block = torch.nn.Identity()
        x = torch.ones(1, 3, 2)
        with self.assertRaisesRegex(RuntimeError, 'test failure'):
            with r.reverse(block, torch.tensor([2., 0.])) as calls:
                y = block(x)
                self.assertTrue(torch.equal(x[:, :-1], y[:, :-1]))
                self.assertEqual(y[0, -1].tolist(), [-1., 1.])
                self.assertTrue(torch.equal(block(x[:, -1:]), y[:, -1:]))
                self.assertEqual(calls, [3, 1])
                raise RuntimeError('test failure')
        self.assertTrue(torch.equal(x, block(x)))

    def test_reverse_targets_selected_natural_style_and_preserves_angry_path(self):
        with patch.object(r, 'STYLES', r.STYLES):
            r.configure_emotion(None)
            self.assertEqual(r.STYLES, ('neutral', 'angry'))
            angry = r.OUT
            r.o.write_json(self.root/'selection.json', dict(emotion='happy'))
            r.configure_emotion(None)
            self.assertEqual(r.STYLES, ('neutral', 'happy'))
            self.assertNotEqual(angry, r.OUT)
            r.configure_emotion('angry')
            self.assertEqual(r.OUT, angry)
