from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import MagicMock, patch

import torch
import diffa_bbh_mmlu as m


class AlternatingTests(TestCase):
    def test_order(self):
        self.assertEqual(m.ORDER[::2], tuple(m.BBH))
        self.assertEqual(m.ORDER[1::2], tuple(m.MMLU))
        self.assertEqual(len(set(m.ORDER)), 8)
        self.assertEqual(list(m.ARMS), ['neutral', 'natural-angry', 'steered-angry'])

    def test_split_and_sports_duplicates(self):
        sports = 'sports_understanding'
        rows = [dict(input=f'Q{i}', target='yes') for i in range(248)]
        raw = json.dumps(dict(examples=rows+rows[:2]))
        d = m.split(sports,raw)
        self.assertEqual(d,m.split(sports,raw))
        self.assertEqual(len(d['test_ids']),124)
        self.assertEqual(len(d['excluded']),2)
        self.assertFalse(set(d['test_ids']) & set(d['collection_ids']))
        self.assertTrue(all('answer' not in d['bank'][q] for q in d['collection_ids']))
        self.assertTrue(m.format_ok(sports,{},'Because.\nThe answer is no.'))
        self.assertFalse(m.format_ok(sports,{},'No'))
        self.assertTrue(m.format_ok('reasoning_about_colored_objects',{'question':'X\n(R) red'},'The answer is (R).'))
        with self.assertRaisesRegex(ValueError,'Conflicting'):
            m.split(sports,json.dumps(dict(examples=rows+[dict(input='Q1',target='no')])))

    def test_mmlu_final_and_format(self):
        item = dict(answer='(B)',question='Which?\nOptions:\n(A) red\n(B) blue\n(C) grey\n(D) green')
        self.assertTrue(all(m.mmlu_score(item,'Reasoning\nThe answer is (B).').values()))
        for text in ('B','(b)','Answer: B','blue','The answer is B.'):
            result=m.mmlu_score(item,text)
            self.assertTrue(result['flexible-extract'])
            self.assertFalse(result['strict-match'])
            self.assertFalse(result['format-compliant'])
        for text in ('','I considered (B) but cannot decide.','(B)\nThe answer is (A).','A or B'):
            self.assertFalse(m.mmlu_score(item,text)['flexible-extract'])
        self.assertTrue(m.mmlu_score(item,'The answer is (A).')['format-compliant'])

    def test_resume_and_held_out(self):
        with TemporaryDirectory() as tmp, patch.object(m, 'OUT', Path(tmp)), \
                patch.object(m.divergence.pilot, 'measure', return_value=dict(step=1,delta=torch.ones(4096))) as measure, \
                redirect_stdout(StringIO()):
            plan=dict(bank={'fit':dict(question='Fit'), 'test':dict(question='Test\nOptions:\n(A) red\n(B) blue\n(C) grey\n(D) green',answer='(A)')},
                      collection_ids=['fit'],test_ids=['test'],instruction=m.CHOICE)
            run=m.AlternatingRun('formal_logic',plan,{'neutral':'n','angry':'a'})
            m.freeze(run.root/'plan.json',plan)
            model=MagicMock()
            model.generate.return_value=dict(response='The answer is (A).')
            for _ in range(2):
                for arm in m.ARMS:
                    run.generate(model,None,arm)
            self.assertEqual(measure.call_count,1)
            self.assertTrue(measure.call_args.args[-2].endswith('Fit'))
            self.assertEqual([c.args[0] for c in model.generate.call_args_list],['n','a','n'])
            self.assertTrue(all('Test\nOptions:' in c.args[1] for c in model.generate.call_args_list))
            self.assertEqual(model.steer.call_args.args[::2],(31,1.0))
