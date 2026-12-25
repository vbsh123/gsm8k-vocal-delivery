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
    def test_bbh_reports_only_harness_accuracy_without_mutating_saved_metrics(self):
        result = dict(pairs=1, ci95_gain_pp=[0, 0], baseline_correct=1,
                      steered_correct=1, gain_pp=0, wins=0, losses=0, mcnemar_exact_p=1)
        metrics = dict.fromkeys(('strict-match', 'flexible-extract', 'format-compliant'), result)
        for task in ('temporal_sequences', 'tracking_shuffled_objects_three_objects', 'philosophy'):
            with redirect_stdout(StringIO()) as output:
                m.AlternatingRun(task, {}, {}).report({'neutral': metrics, 'natural-angry': metrics})
            for ref in ('neutral', 'natural-angry'):
                self.assertIn(f'vs {ref} strict-match', output.getvalue())
                self.assertIn(f'vs {ref} flexible-extract', output.getvalue())
            self.assertEqual('format-compliant' in output.getvalue(), task == 'philosophy')
            self.assertIn('format-compliant', metrics)

    def test_order(self):
        self.assertEqual(m.ORDER[::2], tuple(m.BBH))
        self.assertEqual(m.ORDER[1::2], tuple(m.MMLU))
        self.assertEqual(len(set(m.ORDER)), 8)
        self.assertEqual(list(m.ARMS), ['neutral', 'natural-angry', 'steered-angry'])

    def test_second_round(self):
        self.assertEqual(m.ORDER2, (
            'web_of_lies', 'professional_psychology', 'tracking_shuffled_objects_three_objects',
            'philosophy', 'disambiguation_qa', 'high_school_psychology'))
        self.assertTrue(set(m.ORDER).isdisjoint(m.ORDER2))
        self.assertEqual([m.source(t)[2] for t in m.ORDER2], [250, 609, 250, 311, 250, 534])
        self.assertEqual(m.ORDER2[::2], tuple(m.BBH2))
        self.assertEqual(m.ORDER2[1::2], tuple(m.MMLU2))

    def test_web_of_lies_labels(self):
        task = 'web_of_lies'
        raw = json.dumps(dict(examples=[dict(input=f'Question {i}', target=g)
                                        for i, g in enumerate(('Yes', 'No'))]))
        self.assertEqual([g for _, _, g in m.examples(task, raw)], ['yes', 'no'])
        self.assertTrue(m.format_ok(task, {}, 'Reasoning.\nThe answer is yes.'))
        self.assertFalse(m.format_ok(task, {}, 'The answer is (A).'))
        with self.assertRaisesRegex(ValueError, 'Invalid yes/no'):
            list(m.examples(task, raw.replace('Yes', 'Maybe')))

    def test_psychology_punctuation_duplicates(self):
        task = 'professional_psychology'
        rows = [(str(i), f'Question {i}\nOptions:\n(A) It’s true.\n(B) No.', '(A)') for i in range(609)]
        rows.append(('copy', "Question 0\nOptions:\n(A) It's true\n(B) No.", '(A)'))
        with patch.object(m, 'examples', return_value=rows):
            plan = m.split(task, None)
            self.assertEqual(plan['excluded'], {'copy': '0'})
            self.assertEqual(plan['bank']['0']['question'], rows[0][1])
            self.assertEqual(len(plan['test_ids']), 305)
            self.assertEqual(len(plan['collection_ids']), 304)
            rows[-1] = ('copy', rows[-1][1], '(B)')
            with self.assertRaisesRegex(ValueError, 'Conflicting'):
                m.split(task, None)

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
