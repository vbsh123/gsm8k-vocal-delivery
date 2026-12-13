from types import SimpleNamespace
import unittest

import torch

import kimi_l12_audit as audit


class AuditTests(unittest.TestCase):
    def test_cancellation_and_agreement(self):
        x = torch.ones(10, 2)
        g = audit.geometry(x)
        self.assertEqual(g['positive'], 10)
        self.assertGreater(g['norm'], g['null95'])
        x[::2] *= -1
        g = audit.geometry(x)
        self.assertEqual(g['norm'], 0)
        self.assertEqual(g['positive'], 0)
        self.assertGreater(g['average_norm'], 0)

    def test_fit_and_schedule_are_independent(self):
        class Layer(torch.nn.Module):
            def forward(self, x):
                return x, None

        layer = Layer()
        model = SimpleNamespace(layers={12: layer})
        vectors = {'whole': torch.ones(2), 'aligned': torch.ones(2)*3}
        x = torch.zeros(1, 4, 2)
        for arm in audit.ARMS:
            name, schedule = arm[0].split('-')
            with audit.intervention(model, vectors, arm):
                for i in range(20):
                    h = layer(x)[0]
                    self.assertEqual(h[0, :-1].sum(), 0)
                    edit = schedule == 'all' or i in (0, 1, 4, 8, 16)
                    self.assertTrue(torch.equal(h[0, -1], vectors[name]*arm[2]*edit))
            self.assertEqual(layer(x)[0].sum(), 0)

    def test_audit_rebuilds_saved_vectors_and_rejects_wrong_fit(self):
        from contextlib import redirect_stdout
        from io import StringIO
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch

        with TemporaryDirectory() as tmp, patch.object(audit, 'BASE', Path(tmp)), redirect_stdout(StringIO()):
            splits = audit.fit.partition(audit.fit.read(audit.fit.SPLIT))
            audit.write_json(Path(tmp)/'protocol.json', dict(splits=splits, layers=list(range(28)),
                                                            prefix_lengths=list(audit.fit.POSITIONS)))
            x = torch.ones(28, 3584)
            saved = {'whole': x*2, 'aligned': x}

            def load(path, **kw):
                return saved if path.name == 'vectors.pt' else dict(q=path.stem, aligned=x, whole=2*x)

            with patch('torch.load', side_effect=load):
                self.assertTrue(torch.equal(audit.audit()['whole'], 2*x[12]))
                saved['whole'] = -saved['whole']
                with self.assertRaisesRegex(ValueError, 'disagrees'):
                    audit.audit()
