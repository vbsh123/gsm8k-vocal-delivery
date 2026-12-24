import contextlib
import gzip
import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

import export_paper_answers as pack


class AnswersTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / 'checkout'
        self.root.mkdir()

    def save(self, path, obj):
        path = self.root / path
        path.parent.mkdir(parents=True, exist_ok=True)
        data = obj if isinstance(obj, bytes) else json.dumps(obj).encode()
        path.write_bytes(data)
        return pack.sha(data)

    def run_export(self, mode, older=False):
        with contextlib.redirect_stdout(io.StringIO()):
            path = pack.export(mode, self.root, self.root.parent, older)
        pack.verify(path)
        z = zipfile.ZipFile(path)
        self.addCleanup(z.close)
        return z

    def test_diffa_separate_angry_pilot_and_signed_strengths(self):
        d = pack.DIFFA
        pilot = d/'ifeval-angry-divergence'
        ref = {'ifeval': {'split': {'test_ids': ['q'] + [str(i) for i in range(270)]}}}
        self.save('data/diffa-flipped-1k/reference.json.gz', gzip.compress(json.dumps(ref).encode()))
        receipt = self.save(pilot/'protocol.json', {})
        row = dict(record=dict(question_id='q', order=''), protocol=receipt, response='x', metrics={'ok': False})
        self.save(pilot/'scores.jsonl', pack.encode([row]))
        self.save(d/'divergence-all/strengths/pbif/sad/x-1.5/answers/r.json', dict(record={'question_id': 'p', 'order': 'tau+1'}, response='partial'))
        self.save(d/'divergence-all/strengths/pbif/sad/x-1.5/answers/.temp.json', b'bad')
        self.save('outputs/diffa-reasoning-numeric-512/gsm1k/neutral/scores.jsonl', b'bad')
        self.save('outputs/diffa-reasoning-extra-512/asdiv/plan.json', {'test_ids': ['q']})
        self.save('outputs/diffa-reasoning-extra-512/asdiv/steered-angry/scores.jsonl', pack.encode([row]))
        z = self.run_export('diffa')
        self.assertEqual(json.loads(z.read(str(pilot/'scores.jsonl'))), row)
        self.assertFalse(any('reasoning' in k for k in z.namelist()))
        self.assertIn('x-1.5/scores.jsonl,1,0,198', z.read('coverage.csv').decode())
        z = self.run_export('diffa', True)
        self.assertTrue(any('asdiv' in k for k in z.namelist()))
        self.assertFalse(any('gsm1k' in k for k in z.namelist()))

    def test_portable_transfer_only(self):
        base = self.root.parent / 'diffa-mix' / pack.MIX
        tasks = {t: dict(rows=[dict(question_id=str(i), order='') for i in range(n)])
                 for t, n in pack.TASKS.items()}
        receipt = self.save(base/'inputs.json', dict(tasks=tasks))
        arm = 'transfer/ifeval/from-mathif-angry'
        row = dict(record=tasks['ifeval']['rows'][0], response='sample', arm=arm, protocol=receipt)
        self.save(base/arm/'answers/000.json', row)
        self.save(base/'compose/ifeval/angry+happy/answers/000.json', b'bad')
        z = self.run_export('transfer')
        self.assertFalse(any('compose' in k for k in z.namelist()))
        self.assertEqual(len(z.read('coverage.csv').splitlines()), 25)
        self.assertEqual(json.loads(z.read(str(pack.MIX/arm/'scores.jsonl'))), row)

    def test_kimi_paired_metrics_attached_by_id_and_order(self):
        sweep = pack.SWEEP
        self.save(sweep/'protocol.json', {'splits': {'test': ['q', 'p'], 'dev': []}})
        name = 'divergence-all-L22-x1'
        scores = {name: [{'strict_prompt': False}, {'strict_prompt': True}]}
        self.save(sweep/'test-x1/paired.json', dict(ids=['q','p'], metrics=scores, protocol='abc'))
        self.save(sweep/'test-x1'/name/'p.json', dict(q='p', response='foo', arm=name, protocol='abc'))
        base = pack.KIMI/'L22-x1/pbif/sad'
        receipt = self.save(base/'protocol.json', {'strength': 1})
        token = self.save(pack.KIMI/'pbif/protocol.json', dict(test=['r']))
        orders = {}
        for o, val in [('tau+1', 0.8), ('tau-1', 0.3)]:
            orders[o] = {'r': dict(neutral={'constraints': 0.5}, edited={'constraints': val})}
            for arm, path, check in [('sad', base, receipt), ('neutral', pack.KIMI/'pbif', token)]:
                self.save(path/'answers'/arm/(o+'.json'),
                          dict(q='r', order=o, arm=arm, response='', protocol=check))
        self.save(base/'paired.json', dict(scores=orders, protocol=receipt))
        z = self.run_export('kimi')
        self.assertTrue(json.loads(z.read(str(sweep/'test-x1'/(name+'.jsonl'))))['metrics']['strict_prompt'])
        rows = map(json.loads, z.read(str(base/'answers.jsonl')).splitlines())
        self.assertEqual({r['order']: r['metrics']['constraints'] for r in rows}, {'tau+1':0.8,'tau-1':0.3})

    def test_empty_and_duplicate_export_never_publish(self):
        with self.assertRaises(FileNotFoundError):
            self.run_export('diffa')
        r = dict(record={'question_id':'q'}, response='x', metrics={})
        self.save(pack.DIFFA/'ifeval-angry-divergence/scores.jsonl', pack.encode([r, r]))
        with self.assertRaises(ValueError):
            self.run_export('diffa')
        self.assertFalse(list(self.root.parent.glob('*.zip')))
