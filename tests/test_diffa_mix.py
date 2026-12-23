from contextlib import nullcontext
from itertools import permutations
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import torch

import diffa_mix as mix


class MixTests(unittest.TestCase):
    def test_coverage(self):
        jobs = mix.schedule('all', '1/1')
        self.assertEqual(len(jobs), 78)
        self.assertEqual(len({a.name for a in jobs}), len(jobs))
        self.assertEqual({(a.source, a.target, a.first) for a in jobs if not a.second},
                         {(s, t, e) for s, t in permutations(mix.TASKS, 2) for e in mix.STYLES})
        for t in mix.TASKS:
            pairs = [a for a in jobs if a.target == t and a.second]
            self.assertTrue(all(a.source == t for a in pairs))
            self.assertEqual({(a.first, a.second[1:]) for a in pairs if a.second[0] == '-'},
                             set(permutations(mix.STYLES, 2)))
            self.assertEqual(len({frozenset([a.first, a.second[1:]]) for a in pairs if a.second[0] == '+'}), 6)
        for n in (2, 3):
            shards = [mix.schedule('all', f'{i+1}/{n}') for i in range(n)]
            self.assertCountEqual(jobs, sum(shards, []))
            if n == 2:
                for shard in shards:
                    self.assertEqual(sum(mix.SIZES[a.target] for a in shard), 8827)
                    self.assertEqual(shard, sorted(shard, key=lambda a: bool(a.second)))
        for bad in ('1/0', '0/2', '3/2', '1/27'):
            with self.assertRaises(ValueError):
                mix.schedule('all', bad)

    def test_dedicated_hosts_partition(self):
        transfer = mix.schedule('transfer', '1/1')
        compose = mix.schedule('compose', '1/1')
        self.assertTrue(all(a.source != a.target and not a.second for a in transfer))
        self.assertTrue(all(a.source == a.target and a.second for a in compose))
        self.assertEqual(len(compose), 54)
        self.assertEqual(sum(mix.SIZES[a.target] for a in compose), 12222)
        self.assertCountEqual(transfer + compose, mix.schedule('all', '1/1'))

    def test_signs_and_sources(self):
        data = {t: dict(vectors={'angry': dict(values=[v] * 4096), 'happy': dict(values=[1] * 4096)})
                for t, v in [('ifeval', 3), ('mathif', 4)]}
        for source, second, expected in [('mathif', '', 4), ('ifeval', '-happy', 2), ('ifeval', '+happy', 4)]:
            arm = mix.Arm('ifeval', source, 'angry', second)
            self.assertTrue(torch.all(arm.vector(data) == expected))
            self.assertEqual(arm.controls, ['neutral', '+angry'] + ([second] if second else []))

    def test_resume_and_matched_controls(self):
        arm = mix.Arm('ifeval', 'ifeval', 'angry', '-happy')
        data = dict(rows=[dict(question_id=p, prompt=p, order='', style='neutral') for p in ('a', 'b')],
                    controls={s: [dict(strict_prompt=False)] * 2 for s in arm.controls},
                    vectors={'angry': dict(values=[3] * 4096), 'happy': dict(values=[1] * 4096)})
        backend = Mock()
        backend.steer.side_effect = lambda *args: nullcontext()
        backend.generate.side_effect = [dict(response='one'), RuntimeError('paused'), dict(response='two')]
        metrics = [dict(strict_prompt=True), dict(strict_prompt=False)]
        with TemporaryDirectory() as tmp, patch.object(mix, 'OUT', Path(tmp)), \
                patch.object(mix, 'evaluate', return_value=metrics) as score:
            with self.assertRaisesRegex(RuntimeError, 'paused'):
                mix.run_arm(arm, {'ifeval': data}, 'test', backend)
            mix.run_arm(arm, {'ifeval': data}, 'test', backend)
            self.assertEqual(backend.generate.call_count, 3)
            score.assert_called_once_with('ifeval', data, ['one', 'two'])
            result = json.loads((Path(tmp) / arm.name / 'paired-summary.json').read_text())
            self.assertEqual(list(result['comparisons']), arm.controls)
            self.assertEqual(result['comparisons']['neutral'][0]['gain_pp'], 50)
            with self.assertRaisesRegex(ValueError, 'Incompatible'):
                mix.run_arm(arm, {'ifeval': data}, 'wrong', backend)

    def test_order_and_prompt_weighting(self):
        rows = [dict(order=s) for s in ('tau+1', 'tau-1', 'tau+1')]
        a = [dict(instructions=v) for v in [[False], [True], [True, True]]]
        b = [dict(instructions=v) for v in [[True], [False], [True, True]]]
        self.assertEqual([(r['order'], r['n'], r['gain_pp']) for r in mix.compare(rows, a, b)],
                         [('tau+1', 2, 50), ('tau-1', 1, -100)])
