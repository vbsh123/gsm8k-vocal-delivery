from contextlib import nullcontext
from itertools import permutations
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import diffa_transfer_six as six


class CrossTask(unittest.TestCase):
    def test_coverage_and_no_repeated_transfers(self):
        old = six.mix.schedule('transfer', '1/1')
        new = list(six.schedule())
        self.assertEqual(len(new), 96)
        self.assertEqual(sum(six.SIZES[j.target] for j in new), 28848)
        self.assertNotIn('gsm1k', six.SIZES)
        self.assertEqual({(j.source, j.target, j.first) for j in old+new},
                         {(s,t,e) for s,t in permutations(six.SIZES, 2) for e in six.mix.STYLES})

    def test_arithmetic(self):
        self.assertTrue(all(six.arithmetic('1234', 'First 12. Then #### 1,234').values()))
        self.assertTrue(six.arithmetic('-3', 'final -3')['flexible-numeric'])
        self.assertFalse(six.arithmetic('-3', 'final -3')['format-compliant'])
        self.assertFalse(six.arithmetic('4', '#### 3 and then 4')['strict-match'])
        self.assertFalse(any(six.arithmetic('4', '').values()))

    def test_source_target_overlap_and_resume(self):
        arm = six.mix.Arm('mathif','gsm8k','happy')
        data = {'gsm8k':dict(vectors={'happy':dict(values=[1]*4096)}),
                'mathif':dict(rows=[dict(question_id=q, prompt=q, order='', style='neutral')
                                     for q in ('a','b','c')],
                              controls={'neutral':[dict(hard=False)]*3})}
        model = Mock()
        model.steer.side_effect = lambda *_: nullcontext()
        model.generate.return_value = {'response':'reply'}
        with TemporaryDirectory() as tmp, patch.object(six.mix,'OUT',Path(tmp)), \
                patch.object(six.mix,'evaluate',return_value=[dict(hard=x) for x in (True,False,False)]):
            for _ in range(2):
                six.mix.run_arm(arm,data,'r',model,exclude={'a'})
            result = six.read(Path(tmp)/arm.name/'paired-summary.json')['comparisons']
            self.assertEqual(model.generate.call_count,3)
            self.assertEqual(result['neutral'][0]['n'],3)
            self.assertEqual(result['neutral-disjoint'][0]['n'],2)
            self.assertEqual(result['neutral-disjoint'][0]['wins'],0)
            self.assertEqual(six.normalized('A b? Let\'s think step by step.'),six.normalized('a  b?'))
