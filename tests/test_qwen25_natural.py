import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import qwen25_natural as n
from v2.utils import write_json, digest


class Natural(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        for mod, name, value in [(n, 'OUT', Path(tmp.name)/'natural'),
                                 (n.follow, 'SOURCE', Path(tmp.name)/'spoken')]:
            ctx = patch.object(mod, name, value)
            ctx.start()
            self.addCleanup(ctx.stop)
        self.items = {'pos': ['same', 'tau+1'], 'neg': ['same', 'tau-1']}
        path = n.follow.SOURCE/'pbif/plan.json'
        write_json(path, {})
        def source(task, *, natural_out):
            self.assertEqual((task, natural_out), ('pbif', n.OUT))
            spec = dict(start='neutral', prior='prior', source=digest(path), orders=['tau+1', 'tau-1'])
            wavs = {(k, s): (k, s) for k in self.items for s in n.STYLES}
            return spec, dict(test=self.items), wavs
        ctx = patch.object(n.follow, 'source', side_effect=source)
        ctx.start()
        self.addCleanup(ctx.stop)

    def test_heldout_natural_only_resume_and_scoring(self):
        self.assertEqual(n.TASKS, ('mathif', 'pbif'))
        with patch.object(n.follow, 'previous', side_effect=[dict(response='neutral'), None]) as reuse:
            jobs = n.prepare('pbif')
        self.assertEqual(reuse.call_count, 2)
        self.assertEqual([wav for _, wav in jobs], [('pos', 'terrified'), ('neg', 'neutral'), ('neg', 'terrified')])
        def metrics(task, rows):
            return [dict(constraints=float(r['response']=='terrified' and r['order']=='tau+1'),
                         all_seven=False, instructions=[False]*7) for r in rows]
        with patch.object(n.qwen, 'prepare_inputs', side_effect=lambda m,p,w,c:w), \
                patch.object(n.qwen, 'generate_tokens', side_effect=lambda m,p,x,b:(x[1], [42])) as gen, \
                patch.object(n.follow, 'metrics', side_effect=metrics):
            n.generate('pbif', jobs[:1], None, Mock())
            partial = n.score('pbif')
            self.assertEqual(partial['tau+1 constraints']['n'], 1)
            self.assertNotIn('tau-1 constraints', partial)
            with self.assertRaisesRegex(ValueError, 'Incomplete natural pair'):
                n.score('pbif', final=True)
            with patch.object(n.follow, 'previous', return_value=None):
                n.generate('pbif', n.prepare('pbif'), None, Mock())
            self.assertEqual(n.prepare('pbif'), [])
            self.assertEqual(gen.call_count, 3)
            self.assertTrue(all(call.args[-1]==1024 for call in gen.call_args_list))
            result = n.score('pbif', final=True)
            self.assertEqual(result['tau+1 constraints']['gain_pp'], 100)
            self.assertEqual(result['tau-1 constraints']['gain_pp'], 0)
            self.assertEqual(result['tau-1 all_seven']['mcnemar_exact_p'], 1)

    def test_mismatched_control_is_rejected(self):
        with patch.object(n.follow, 'previous', return_value=dict(response='ok')):
            n.prepare('pbif')
        path = n.path('pbif', 'pos', 'neutral')
        write_json(path, dict(n.read(path), style='terrified'))
        with self.assertRaisesRegex(ValueError, 'Incompatible natural answer'):
            n.prepare('pbif')
