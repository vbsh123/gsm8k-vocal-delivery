import io
import tempfile
import unittest
from contextlib import nullcontext, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import torch

import kimi_spoken_l12 as full
import qwen_spoken_l19 as qwen
from v2.experiment import row_id
from v2.utils import digest, write_json


class KimiL12Tests(unittest.TestCase):
    def test_live_1k_summary_matches_ids_without_releasing_queue(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / 'ifeval'
            spec = dict(fit=['fit'], test=['a', 'b', 'c'], orders=[''])
            write_json(out / 'protocol.json', spec)
            write_json(out / 'plan.json', dict(bank={}))
            receipt = digest(out / 'protocol.json')
            controls = {}
            for q in spec['test']:
                r = dict(question_id=q, order='', style='neutral')
                controls[q, '', 'neutral'] = dict(record=r, response='unrelated archive')
                key = row_id(r)
                for arm in full.ARMS:
                    if (q, arm) in [('a', 'sad'), ('c', 'happy')]:
                        continue
                    write_json(out / 'answers' / arm / (key+'.json'),
                               dict(protocol=receipt, key=key, arm=arm, response=arm))

            def scores(cache, bank, rows):
                self.assertEqual([r['question_id'] for r in rows], ['b'])
                return [dict(strict_prompt=rows[0]['response']=='angry', loose_prompt=True)]

            log = io.StringIO()
            with (patch.object(full, 'output_root', return_value=root), patch.object(full, 'RUNS', root),
                  patch.object(full, 'prepare', return_value=(spec, controls)),
                  patch.object(full.ifeval, 'score', side_effect=scores) as scorer, redirect_stdout(log)):
                full.summary(2048)
                scorer.assert_not_called()
                full.summary(1024)
                self.assertEqual(scorer.call_count, 5)
                self.assertIn('answers 86.7%', log.getvalue())
                self.assertIn('1/3 prompts matched', log.getvalue())
                self.assertIn('angry strict_prompt: 0.0% -> 100.0% (+100.00 pp), 1 rescued / 0 broken', log.getvalue())
                self.assertFalse(full.complete('ifeval', 1024))
                with self.assertRaisesRegex(ValueError, 'Missing ifeval'):
                    full.score('ifeval', 1024)
                self.assertFalse((out / 'paired.json').exists())

    def test_frozen_angry_and_paired_donor_fit_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            old = torch.zeros(28, 3584)
            old[12].fill_(17)
            torch.save({'aligned': old}, root/'vectors.pt')
            controls = {('q', order, arm): {'record': dict(question_id='q', order=order, style=arm)}
                        for order in ['a', 'b'] for arm in full.ARMS}
            spec = dict(budget=2048, fit=['q'], orders=['a', 'b'], frozen_angry=digest(root/'vectors.pt'))
            def trace(model, sampler, inputs, *, layers, forced=None, short=False):
                self.assertEqual(layers, (12,))
                if short:
                    self.assertEqual(inputs['style'], 'neutral')
                    number = 0
                else:
                    self.assertEqual(forced, [42])
                    number = full.ARMS.index(inputs['style']) + int(inputs['order'] == 'b')
                return dict(ids=[42], snapshots={(12, 0): torch.full((3584,), number, dtype=torch.float)})
            with (patch.object(full, 'OUT', root), patch.object(full.pilot, 'BASE', root),
                  patch.object(full.aligned, 'trace', side_effect=trace) as traced,
                  patch.object(full.aligned, 'checked_input', side_effect=lambda src,row:row['record'])):
                for _ in range(2):
                    vectors = full.fit_vectors(None, None, 'ifeval', spec, controls, 'protocol')
                    self.assertTrue(torch.equal(vectors['angry'], old[12]))
                    for arm in full.EMOTIONS[1:]:
                        self.assertEqual(vectors[arm][0], full.ARMS.index(arm) + .5)
                self.assertEqual(traced.call_count, 8)

    def test_paired_baseline_is_local_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            task = 'ifeval'
            out = folder/task
            spec = dict(test=['q'], orders=[''])
            write_json(out/'protocol.json', spec)
            write_json(out/'plan.json', dict(bank={'q': {}}))
            receipt = digest(out/'protocol.json')
            controls = {}
            for arm in full.ARMS:
                controls['q','',arm] = dict(record=dict(question_id='q', order='', style=arm),
                                            response='archived pass', metrics=dict(strict_prompt=True, loose_prompt=True))
            key = row_id(controls['q','','neutral']['record'])
            for arm in full.ARMS:
                write_json(out/'answers'/arm/(key+'.json'), dict(protocol=receipt, key=key, arm=arm, response=arm))
            def scores(cache, bank, rows):
                return [dict(strict_prompt=r['response']!='neutral', loose_prompt=True) for r in rows]
            with (patch.object(full, 'OUT', folder), patch.object(full, 'RUNS', folder),
                  patch.object(full, 'prepare', return_value=(spec, controls)),
                  patch.object(full.ifeval, 'score', side_effect=scores)):
                full.score(task)
                self.assertTrue(full.complete(task))
                result = full.aligned.read(out/'paired.json')
                self.assertEqual(result['replay_text_changes'], {'':1})
                self.assertEqual(result['results']['angry strict_prompt']['wins'], 1)

    def test_qwen_cannot_advance_on_kimi_scoring_failure(self):
        calls = []
        with (patch.object(qwen, 'ROOT', Path('/workspace/test')),
              patch.object(qwen, 'lock', return_value=nullcontext()),
              patch.object(qwen.kimi, 'worker', side_effect=lambda:calls.append('screens')),
              patch.object(full, 'run_tasks', side_effect=RuntimeError('scoring stopped')),
              patch.object(qwen.cache, 'release_kimi_weights') as release,
              patch.object(qwen, 'prepare') as prepare):
            with self.assertRaisesRegex(RuntimeError, 'scoring stopped'):
                qwen.worker()
            self.assertEqual(calls, ['screens'])
            release.assert_not_called()
            prepare.assert_not_called()

    def test_1k_reuses_only_1k_pilot_vector(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pilot_root = root / 'pilot1k'
            pilot_root.mkdir()
            old = torch.zeros(28, 3584)
            old[12].fill_(13)
            torch.save(old, pilot_root / 'vectors.pt')
            spec = dict(budget=1024, fit=['q'], orders=[''], frozen_angry=digest(pilot_root / 'vectors.pt'))
            controls = {('q', '', s): {'record': dict(question_id='q', order='', style=s)} for s in full.ARMS}
            def trace(model, sampler, inputs, *, layers, short=False, forced=None):
                if not short:
                    self.assertEqual(forced, [42])
                return dict(ids=[42], snapshots={(12, 0): torch.full((3584,), 1. if short else 4.)})
            with (patch.object(full, 'OUT', root / '2k'), patch.object(full.short, 'OUT', pilot_root),
                  patch.object(full.pilot, 'BASE', root/'absent'), patch.object(full.aligned, 'trace', side_effect=trace),
                  patch.object(full.aligned, 'checked_input', return_value=None)):
                vectors = full.fit_vectors(None, None, 'ifeval', spec, controls, 'receipt')
                self.assertTrue(torch.equal(vectors['angry'], old[12]))
                self.assertTrue(torch.all(vectors['happy'] == 3.).item())
                self.assertTrue((full.output_root(1024)/'ifeval/vectors.pt').is_file())
                self.assertFalse(full.output_root(2048).exists())

    def test_after_qwen_requires_all_four_scoring_receipts(self):
        from unittest.mock import call
        for last_receipt in (True, False):
            with (self.subTest(last_receipt=last_receipt),
                patch.object(qwen, 'ROOT', Path('/workspace/test')),
                patch.object(qwen, 'lock', return_value=nullcontext()),
                patch.object(qwen.kimi, 'worker'),
                patch.object(qwen.full_kimi, 'run_tasks') as runs,
                patch.object(qwen, 'prepare', return_value=({}, {}, {})),
                patch.object(qwen, 'qwen_scored', side_effect=[True]*7+[last_receipt]),
                patch.object(qwen, 'summary')
            ):
                if last_receipt:
                    qwen.worker(kimi_1k_after=True)
                    self.assertEqual(runs.call_args_list, [call(), call(1024)])
                else:
                    with self.assertRaisesRegex(RuntimeError, 'Qwen scoring is incomplete'):
                        qwen.worker(kimi_1k_after=True)
                    runs.assert_called_once_with()
