import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import torch

import kimi_spoken_l12 as full
import qwen_spoken_l19 as qwen
from v2.experiment import row_id
from v2.utils import digest, write_json


class KimiL12Tests(unittest.TestCase):
    def test_frozen_angry_and_paired_donor_fit_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            old = torch.zeros(28, 3584)
            old[12].fill_(17)
            torch.save({'aligned': old}, root/'vectors.pt')
            controls = {('q', order, arm): {'record': dict(question_id='q', order=order, style=arm)}
                        for order in ['a', 'b'] for arm in full.ARMS}
            spec = dict(fit=['q'], orders=['a', 'b'], frozen_angry=digest(root/'vectors.pt'))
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
              patch.object(full, 'run_before_qwen', side_effect=RuntimeError('scoring stopped')),
              patch.object(qwen.cache, 'release_kimi_weights') as release,
              patch.object(qwen, 'prepare') as prepare):
            with self.assertRaisesRegex(RuntimeError, 'scoring stopped'):
                qwen.worker()
            self.assertEqual(calls, ['screens'])
            release.assert_not_called()
            prepare.assert_not_called()
