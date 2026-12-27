from contextlib import ExitStack, redirect_stdout
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import torch

import kimi_ifeval_refit as run
from v2.utils import digest, write_json


class Refit(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        for mod, sub in [(run, 'refit'), (run.old, 'original'), (run.sweep, 'sweep')]:
            stack.enter_context(patch.object(mod, 'OUT', root / sub))
        self.splits = run.sweep.fit.partition(run.read(run.sweep.fit.SPLIT))
        self.first = dict(fit=self.splits['fit'], test=self.splits['test'], orders=[''], task='ifeval')
        self.spec = run.expand(self.first, self.splits)
        self.inputs = {(q, '', style): dict(record=dict(question_id=q, order='', style=style))
                       for q in self.spec['fit'] + self.spec['test'] for style in ('neutral', *run.STYLES)}
        stack.enter_context(patch.object(run.sweep.overnight, 'WIDTH', 2))
        stack.enter_context(patch.object(run.old, 'checked_input', return_value=('clip.wav', 'instruction')))
        stack.enter_context(redirect_stdout(io.StringIO()))

    def test_original_partition_and_order(self):
        original = run.read(run.sweep.fit.SPLIT)
        self.assertCountEqual(original['collection_ids'], self.spec['fit'])
        self.assertCountEqual(original['test_ids'], self.spec['test'])
        self.assertEqual(run.jobs(True)[:4], run.jobs(False))
        self.assertEqual(len(set(run.jobs(True))), 32)
        self.splits['dev'][0] = self.splits['test'][0]
        with self.assertRaises(ValueError):
            run.expand(self.first, self.splits)

    def fitted(self, style):
        delta = torch.ones(28, 2)
        with patch.object(run.old, 'OUT', run.OUT), patch.object(
                run.sweep, 'collect', side_effect=lambda *_: ({'angry': 'text'}, delta)) as collect:
            result = run.old.directions(None, None, self.spec, self.inputs, 'new', style)
        return collect.call_count, result

    def test_without_original_and_resume(self):
        run.extend('happy', self.spec, self.inputs, 'new')
        self.assertEqual(self.fitted('happy')[0], 254)
        self.assertEqual(self.fitted('happy')[0], 0)

    def test_extend_both_id_conventions_and_weight_only_divergent(self):
        for style in ('angry', 'terrified'):
            angry = style == 'angry'
            src = run.old.vector_file('ifeval', style)
            path = (run.sweep.OUT if angry else run.old.OUT / 'ifeval') / 'protocol.json'
            write_json(path, self.first)
            ids = self.first['fit'] if angry else [k for *_, k in run.old.records(self.first, self.inputs, 'fit')]
            state = dict(ids=ids, count=170, protocol=digest(path))
            if not angry:
                state['style'] = style
            total = torch.full((28, 2), 340., dtype=torch.float64)
            run.save_tensor(src, dict(state, vectors=(total / 170).float()))
            run.save_tensor(src.with_name('partial.pt'), dict(state, total=total))
            with patch.object(run.old, 'original_sweep'):
                run.extend(style, self.spec, self.inputs, 'new')
            n, v = self.fitted(style)
            self.assertEqual(n, 64)
            self.assertTrue(torch.equal(v, torch.full_like(v, 404 / 234)))
            self.assertEqual(run.sweep.overnight.tensor(src)['count'], 170)

    def test_mismatched_sum_rejected(self):
        src = run.old.vector_file('ifeval', 'happy')
        write_json(src.parent.parent / 'protocol.json', {})
        run.save_tensor(src, {})
        run.save_tensor(src.with_name('partial.pt'),
                        dict(protocol='wrong', count=190, total=torch.ones(28, 2)))
        with self.assertRaises(ValueError):
            run.extend('happy', self.spec, self.inputs, 'new')

    def test_queue_lock_and_launch(self):
        write_json(run.OUT / 'ifeval/plan.json', {})
        with (patch.object(run, 'prepare', return_value=(self.spec, self.inputs, 'new')),
              patch.object(run.spoken, 'RUNS', run.OUT),
              patch.object(run, 'SCORER', run.SCRIPT),
              patch.object(run, 'KIMI_PYTHON', run.SCRIPT),
              patch.object(run.subprocess, 'Popen') as launch):
            with run.lock(run.OUT / 'worker.lock'), self.assertRaises(BlockingIOError):
                run.start(False)
            launch.assert_not_called()
            run.start(True)
            self.assertEqual(launch.call_args.args[0][-2:], ['worker', '--strengths'])
            self.assertTrue(launch.call_args.kwargs['pass_fds'])

    def test_generate_reuses_neutral_and_never_reuses_old_edits(self):
        fake_model = Mock(settings={}, layers=[torch.nn.Linear(2, 2)] * 28)
        fake_model.generate.return_value = {'response': 'new answer'}
        spec = dict(self.spec, model={}, test=self.spec['test'][:1])
        original = run.old.OUT / 'ifeval'
        write_json(original / 'protocol.json', self.first)
        key = next(run.old.records(spec, self.inputs, 'test'))[3]
        write_json(original / 'answers/neutral' / (key + '.json'),
                   dict(protocol=digest(original / 'protocol.json'), key=key,
                        arm='neutral', response='saved neutral'))
        for style in run.STYLES:
            self.fitted(style)
        with (patch.object(run, 'prepare', return_value=(spec, self.inputs, 'new')),
              patch.object(run.sweep.fit, 'Kimi', return_value=fake_model),
              patch.dict('sys.modules', {'kimia_infer.utils.sampler': Mock()}),
              patch.object(run.subprocess, 'run') as scorer):
            run.generate(False)
            self.assertEqual(fake_model.generate.call_count, 4)
            self.assertEqual(scorer.call_count, 4)
            self.assertEqual(run.spoken.answer(run.OUT, 'neutral', key, 'new'), 'saved neutral')
            run.generate(False)
            self.assertEqual(fake_model.generate.call_count, 4)

    def test_score_pairs_each_prompt_and_instruction(self):
        spec = dict(self.spec, test=self.spec['test'][:2])
        path = run.OUT / 'arm'
        write_json(run.OUT / 'ifeval/plan.json', dict(bank={}))
        def scores(flags):
            return {f'{m}_{k}': v for m in ('strict', 'loose')
                    for k, v in [('instructions', flags), ('prompt', all(flags))]}
        metrics = list(map(scores, [[False], [True], [True, False], [True, False]]))
        with (patch.object(run, 'prepare', return_value=(spec, self.inputs, 'new')),
              patch.object(run, 'arm', return_value=(path, 'stamp')),
              patch.object(run.spoken, 'RUNS', run.OUT),
              patch.object(run.spoken, 'answer', return_value='ok'),
              patch.object(run.sweep.fit.ifeval, 'score', return_value=metrics)):
            run.score('angry', 1)
        data = run.read(path / 'paired.json')
        self.assertEqual(list(data['scores']['']), spec['test'])
        self.assertEqual(data['results']['strict_prompt']['wins'], 1)
        self.assertEqual(data['results']['loose_instructions_mean_per_prompt']['edited'], .75)


if __name__ == '__main__':
    unittest.main()
