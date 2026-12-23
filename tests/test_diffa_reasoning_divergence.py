import json
from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import MagicMock, patch

import torch

import diffa_reasoning_divergence as run


class ReasoningTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = Path(tmp.name)
        paths = {s: base / s for s in ('neutral', *run.EMOTIONS)}
        for style, path in paths.items():
            path.write_text(style)
        self.paths = paths
        self.source = dict(collection_ids=['a'], test_ids=['b'], bank={
            'a': dict(question='fit'), 'b': dict(question='test', answer='5')})
        for name, value in [('OUT', base / 'out'), ('ORIGINAL', base / 'plans'), ('EXPORT', base / 'export.json')]:
            p = patch.object(run, name, value)
            p.start()
            self.addCleanup(p.stop)

    def test_only_within_task_grid(self):
        self.assertEqual(set(run.SIZES), {'gsm8k', 'multiarith', 'bbh3', 'bbh5'})
        self.assertEqual(set(run.EMOTIONS), {'angry', 'happy', 'sad', 'terrified'})
        self.assertEqual(len(set(run.JOBS)), 16)
        self.assertEqual(sum(run.SIZES[t][1] for t, e in run.JOBS), 4800)

    def test_full_gsm8k_split_and_isolated_resume(self):
        source = run.original('gsm8k')
        fit, test = source['collection_ids'], source['test_ids']
        self.assertEqual((len(fit), len(test)), (659, 660))
        self.assertEqual(set(fit + test), {f'gsm8k_test_{i:05d}' for i in range(1319)})
        self.assertEqual(len({' '.join(r['question'].split()) for r in source['bank'].values()}), 1319)
        self.assertEqual(fit, run.full_gsm8k()['collection_ids'])
        plan = run.make_plan('gsm8k', source, {}, self.paths)
        self.assertEqual(plan, run.make_plan('gsm8k', plan, {}, self.paths))
        self.assertNotEqual(run.Run('gsm8k', plan, self.paths).root, run.OUT / 'gsm8k')
        for task in ('multiarith', 'bbh3', 'bbh5'):
            self.assertEqual(run.task_root(task), run.OUT / task)

    def plan(self, task):
        b = self.source['bank']['b']
        key = sha256(json.dumps([('a', 'fit'), ('b', 'test', '5', b.get('original_input'),
                                                   b.get('original_target'))]).encode()).hexdigest()
        with patch.dict(run.SIZES, {task: (1, 1)}), patch.dict(run.EXPECTED, {task: key}):
            return run.make_plan(task, self.source, dict(budget=512), self.paths)

    def test_written_prompts_and_validation(self):
        for task in run.SIZES:
            if task in run.OBJECTS:
                self.source['bank']['b'].update(original_input='options', original_target='(A)')
            plan = self.plan(task)
            self.assertNotIn('in the audio', plan['instruction'])
            self.assertNotIn('answer', plan['bank']['a'])
            if task in run.OBJECTS:
                self.assertEqual(plan['bank']['b']['source_task'],
                                 'logical_deduction_' + run.OBJECTS[task] + '_objects')
                self.assertIn('The answer is (<letter>).', plan['instruction'])
            else:
                self.assertIn('#### <number>', plan['instruction'])
            self.assertEqual((plan['layer'], plan['strength']), (31, 1))
        self.source['bank']['b']['answer'] = '6'
        with self.assertRaisesRegex(ValueError, 'answer key'):
            self.plan('gsm8k')
        self.source['test_ids'] = ['a']
        with self.assertRaisesRegex(ValueError, 'overlapping'):
            self.plan('gsm8k')

    def test_control_fit_resume_and_pairing(self):
        task = 'gsm8k'
        data = run.Run(task, self.plan(task), self.paths)
        run.freeze(data.root / 'plan.json', data.plan)
        model = MagicMock()
        model.generate.side_effect = [dict(response='wrong'), dict(response='right'), dict(response='wrong')]
        events = [dict(step=1, delta=torch.full((4096,), v)) for v in (1., 2.)]

        def score(cache, bank, rows):
            return [dict(correct=r['response'] == 'right') for r in rows]

        with patch.object(run.gsm8k, 'score', side_effect=score), \
                patch.object(run.divergence.pilot, 'measure', side_effect=events) as measure, \
                redirect_stdout(StringIO()):
            for arm in ('neutral', 'angry', 'happy', 'neutral', 'angry'):
                data.generate(model, None, arm)
            run.summary()
        self.assertEqual([c.args[-1] for c in measure.call_args_list], ['angry', 'happy'])
        self.assertTrue(all(c.args[-2].endswith('\n\nfit') for c in measure.call_args_list))
        self.assertEqual(model.generate.call_count, 3)
        for call in model.generate.call_args_list:
            self.assertEqual(call.args, (self.paths['neutral'], data.plan['instruction'] + '\n\ntest'))
        for call, value in zip(model.steer.call_args_list, [1., 2., 1.], strict=True):
            layer, direction, strength = call.args
            self.assertEqual((layer, strength), (31, 1.0))
            self.assertTrue(torch.all(direction == value))
        for arm, wins in [('angry', 1), ('happy', 0)]:
            stats = run.read(data.root / arm / 'paired-summary.json')
            self.assertEqual(stats['results'][0]['wins'], wins)
        path = next((data.root / 'angry/answers').glob('*.json'))
        run.write_json(path, dict(run.read(path), vector='wrong'))
        with self.assertRaisesRegex(ValueError, 'Incompatible'):
            data.answers('angry', live=True)
