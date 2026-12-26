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

    def test_emotions_use_matching_audio_and_same_task_neutral_without_rerunning_controls(self):
        with TemporaryDirectory() as tmp, patch.object(m, 'ROUND2', Path(tmp)/'round2'), \
                patch.object(m, 'FOLLOWUP', Path(tmp)/'new'), patch.object(m, 'OUT', Path(tmp)/'new'), \
                patch.object(m.divergence, 'cohort') as cohort, patch.object(m, 'original_plan') as plan, \
                patch.object(m.divergence.pilot, 'measure', return_value=dict(step=1, delta=torch.ones(4096))) as measure, \
                redirect_stdout(StringIO()) as output:
            ref = cohort.return_value
            ref.paths = {e: Path(tmp)/e for e in ('neutral', *m.STYLES)}
            for style, path in ref.paths.items():
                path.write_text(style)
            plan.side_effect = lambda task, *_: dict(task=task, instruction=m.CHOICE, collection_ids=['fit'],
                test_ids=['test'], excluded={}, bank={'fit': dict(question='Fit'),
                'test': dict(question='Test\nOptions:\n(A) red\n(B) blue\n(C) grey\n(D) green', answer='(A)')})
            neutral = {'test': {'strict-match': False, 'flexible-extract': False, 'format-compliant': True}}
            with patch.object(m, 'OUT', m.ROUND2):
                for task in m.TASKS:
                    old = m.AlternatingRun(task, plan(task), ref.paths)
                    m.freeze(old.root/'plan.json', old.plan)
                    m.freeze(old.root/'scorer.json', {})
                    m.freeze(old.root/'neutral/metrics.json', neutral)
                    protocol = old.root/'neutral/protocol.json'
                    m.freeze(protocol, dict(plan=m.digest(old.root/'plan.json'), arm='neutral', sign=None))
                    row = old.rows('test_ids')[0]
                    (old.root/'neutral/scores.jsonl').write_text(json.dumps(
                        dict(record=row, response='The answer is (B).', protocol=m.digest(protocol),
                             vector=None, metrics=neutral['test'])))
            runs = m.prepare()
            self.assertEqual([(r.task, r.plan['emotion']) for r in runs],
                             [(t,e) for e in ('happy','sad','terrified') for t in
                              ('tracking_shuffled_objects_three_objects','philosophy')])
            for r in runs:
                style = r.plan['emotion']
                self.assertEqual(r.jobs, ['natural-'+style, 'steered-'+style])
                self.assertEqual(m.read(r.root/'neutral/metrics.json'), neutral)
                self.assertEqual(r.treatment(r.jobs[0]), [style, None])
                self.assertEqual(r.treatment(r.jobs[1]), ['neutral', style])
            model = MagicMock()
            model.generate.return_value = dict(response='The answer is (A).')
            for r in runs[1::2]:
                for arm in r.jobs:
                    r.generate(model, None, arm)
                summary = m.read(r.root/r.jobs[1]/'paired-summary.json')
                self.assertEqual(set(summary), {'neutral', r.jobs[0]})
                self.assertEqual(summary['neutral']['strict-match']['wins'], 1)
                self.assertEqual(summary[r.jobs[0]]['strict-match']['wins'], 0)
                r.generate(model, None, r.jobs[1])
            self.assertEqual([c.args[-1] for c in measure.call_args_list], list(m.STYLES))
            self.assertEqual([c.args[0].name for c in model.generate.call_args_list],
                             ['happy','neutral','sad','neutral','terrified','neutral'])
            m.summary()
            self.assertIn('6/12 answers (50.0%), 6 settings scored', output.getvalue())
            bad = m.ROUND2/'philosophy/neutral/scores.jsonl'
            bad.write_text(bad.read_text().replace('Test', 'Changed'))
            with self.assertRaisesRegex(ValueError, 'Incompatible neutral'):
                m.prepare()

    def test_ee_repeated_distractor_preserves_original_options(self):
        import pyarrow.parquet as pq
        row = dict(subject=m.EE_TASK, question='Energy?', answer=1,
                   choices=['0.015 joule.', '0.15 joule.', '0.015 joule.', '1.15 joule.'])
        valid = dict(row, choices=list('ABCD'))
        with patch.object(pq, 'read_table') as read:
            read.return_value.to_pylist.return_value = [valid] * 21 + [row]
            q, prompt, gold = list(m.examples(m.EE_TASK, b''))[-1]
            self.assertEqual(q, 'mmlu_electrical_engineering_0021')
            self.assertIn('(C) 0.015 joule.', prompt)
            self.assertEqual(gold, '(B)')
            row['answer'] = 0
            with self.assertRaisesRegex(ValueError, 'Invalid MMLU row'):
                list(m.examples(m.EE_TASK, b''))

    def test_independent_angry_screens(self):
        self.assertEqual(len({m.screen_out(flag) for flag in m.SCREENS}), len(m.SCREENS))
        for flag, task, size in [('cs', 'high_school_computer_science', 100),
                                 ('college-cs', 'college_computer_science', 100),
                                 ('ee', 'electrical_engineering', 145)]:
            with self.subTest(flag=flag):
                self.assertEqual(m.SCREENS[flag][0], task)
                self.assertIn('/'+task+'/', m.source(task)[0])
                self.assertNotIn(task, m.ORDER + m.ORDER2 + m.TASKS)
                self.assertEqual(m.source(task)[2], size)
                rows = [(str(i), f'Question {i}\nOptions:\n(A) one\n(B) two\n(C) three\n(D) four', '(B)')
                        for i in range(size)]
                with patch.object(m, 'examples', return_value=rows):
                    plan = m.split(task, b'')
                self.assertEqual((len(plan['collection_ids']), len(plan['test_ids'])), (size // 2, size - size // 2))
                self.assertFalse(set(plan['collection_ids']) & set(plan['test_ids']))
                run = m.AlternatingRun(task, dict(plan, instruction=m.CHOICE), {})
                self.assertEqual(run.jobs, ['neutral', 'natural-angry', 'steered-angry'])
                row = run.rows('test_ids')[0]
                self.assertTrue(row['prompt'].startswith(m.CHOICE))
                self.assertTrue(all(run.score([dict(record=row, response='The answer is (B).')])[0].values()))

    def test_priority_preflight_before_interrupt_and_scoped_restart(self):
        import os
        with TemporaryDirectory() as tmp, patch.object(m, 'ROOT', Path(tmp)), \
                patch.object(m.divergence.pilot, 'start') as start, \
                patch('diffa_ifeval_active_2k.stop_session', return_value=True) as stop, \
                patch.object(m, 'uses_gpu_queue') as ready, \
                patch.dict(os.environ, {'DIFFA_MMLU_SCREEN': 'cs'}), redirect_stdout(StringIO()):
            # No competing follow-up, or CS exited before needing the GPU.
            ready.side_effect = [False, True, False]
            m.prioritize_screen('cs', 'CS')
            m.prioritize_screen('cs', 'CS')
            stop.assert_not_called()
            self.assertEqual(start.call_count, 2)
            ready.side_effect = [True, True, True]
            m.prioritize_screen('cs', 'CS')
            stop.assert_called_once_with(m.FOLLOWUP, ['-u', str(Path(m.__file__).resolve()), 'run'])
            self.assertEqual(start.call_args.args[0], m.FOLLOWUP)
            self.assertNotIn('DIFFA_MMLU_SCREEN', os.environ)
            self.assertEqual(os.environ['DIFFA_BBH_MMLU_EMOTIONS'], '1')
            self.assertEqual(os.environ['DIFFA_WAIT_FOR_SCREEN'], 'cs')

    def test_physics_repeated_stems_match_answer_text_even_when_letters_change(self):
        task = m.PHYSICS_TASK
        self.assertNotIn(task, m.ORDER + m.ORDER2 + m.TASKS)
        self.assertNotEqual(m.screen_out('physics'), m.screen_out('cs'))
        rows = [(str(i), f'Q{i}\nOptions:\n(A) red\n(B) blue\n(C) green\n(D) grey', '(B)')
                for i in range(232)]
        duplicate = 'q0.\nOptions:\n(A) red.\n(B) grey.\n(C) blue.\n(D) green.'
        rows.append(('copy', duplicate, '(C)'))
        with patch.object(m, 'examples', return_value=rows):
            plan = m.split(task, b'')
            self.assertEqual(plan['excluded'], {'copy': '0'})
            self.assertEqual([len(plan[k]) for k in ('collection_ids', 'test_ids')], [116, 116])
            self.assertEqual(plan['bank']['0']['question'], rows[0][1])
            rows[-1] = ('copy', duplicate, '(B)')
            with self.assertRaisesRegex(ValueError, 'Conflicting answers'):
                m.split(task, b'')
