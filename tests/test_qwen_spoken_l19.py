import io
import tempfile
import unittest
from contextlib import nullcontext, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

import qwen_spoken_l19 as runner
from v2.utils import digest, write_json


class QwenL19Tests(unittest.TestCase):
    def test_half_request_joins_running_queue_and_blocks_last_scorer(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(runner, 'OUT', Path(tmp)):
            root = Path(tmp)
            with (runner.lock(root / 'kimi-1k-after.lock'), patch.object(runner.subprocess, 'Popen') as launch):
                runner.start(kimi_1k_after=True, terrified_half=True)
                launch.assert_not_called()
            self.assertTrue((root / 'terrified-half.requested').is_file())
            with (patch.object(runner, 'prepare', return_value=({}, {}, {})),
                  patch.object(runner, 'paired_results', return_value={}),
                  patch.object(runner.previous, 'half_complete', side_effect=[False, True, True]),
                  patch.object(runner.subprocess, 'run') as run):
                for task in runner.TASKS:
                    write_json(root / task / 'protocol.json', dict(task=task))
                    run.assert_not_called()
                    runner.score(task)
                runner.run_half_if_ready()
                self.assertEqual([c.args[0][-1] for c in run.call_args_list], ['half-run', 'half-score'])
                self.assertTrue(all(c.kwargs['check'] for c in run.call_args_list))

    def test_half_failure_prevents_kimi_handoff_on_restart(self):
        with (tempfile.TemporaryDirectory() as tmp, patch.object(runner, 'OUT', Path(tmp)),
              patch.object(runner, 'ROOT', Path('/workspace/test')),
              patch.object(runner.kimi, 'OUT', Path(tmp)), patch.object(runner.kimi, 'worker'),
              patch.object(runner.full_kimi, 'run_tasks') as kimi,
              patch.object(runner, 'prepare', return_value=({}, {}, {})),
              patch.object(runner, 'qwen_scored', return_value=True),
              patch.object(runner.previous, 'half_complete', return_value=False),
              patch.object(runner.subprocess, 'run'), patch.object(runner, 'summary')):
            (Path(tmp) / 'terrified-half.requested').touch()
            with self.assertRaisesRegex(RuntimeError, 'Holding the Kimi'):
                runner.worker(kimi_1k_after=True)
            kimi.assert_called_once_with()

    def test_half_only_edits_neutral_once_and_scores_against_archived_controls(self):
        selected = runner.previous
        with tempfile.TemporaryDirectory() as tmp, patch.object(selected, 'OUT', Path(tmp)):
            root = Path(tmp)
            write_json(root / 'protocol.json', dict(test=['a', 'b']))
            receipt = digest(root / 'protocol.json')
            for q in ('a', 'b'):
                for arm in ('neutral', 'audio-L19-x-1', 'audio-L19-x-1.5'):
                    write_json(selected.answer_path(arm, q), dict(q=q, arm=arm, protocol=receipt, response=arm))
            model = Mock()
            model.thinker.model.layers = list(range(28))
            data = ({}, ['fit'], ['a','b'], {('a','neutral'): 'clip-a', ('b','neutral'): 'clip-b'})
            with (patch.object(selected, 'prepare', return_value=data),
                  patch.object(selected, 'gpu', return_value=nullcontext()),
                  patch.object(selected.cache, 'disk_target'), patch.object(selected.cache, 'release_kimi_weights'),
                  patch.object(selected, 'wait_for_space'),
                  patch.object(selected.qwen, 'load_model', return_value=(model, Mock())) as load,
                  patch.object(selected.qwen, 'prepare_inputs'),
                  patch.object(selected, 'fit_vectors', return_value={('audio',19): 'v'}) as fit,
                  patch.object(selected.sweep, 'audio_mask', return_value='mask'),
                  patch.object(selected.sweep, 'edit', return_value=nullcontext()) as edit,
                  patch.object(selected.qwen, 'generate_prepared', return_value=('edited', 10)) as gen):
                selected.run(half=True)
                selected.run(half=True)
                load.assert_called_once()
                self.assertEqual(fit.call_args.args[-1], receipt)
                self.assertEqual(gen.call_count, 2)
                self.assertEqual(gen.call_args.args[-1], 1024)
                edit.assert_called_with(19, 'audio', 'v', 'mask', strength=-0.5)
            self.assertEqual(digest(root / 'protocol.json'), receipt)

            def evaluate(cache, bank, batch):
                return [dict(strict_prompt=r['response']=='edited', loose_prompt=True) for r in batch]

            with patch.object(runner.ifeval, 'score', side_effect=evaluate), redirect_stdout(io.StringIO()):
                path = selected.answer_path(selected.HALF, 'b')
                path.rename(root / 'pending')
                selected.half_summary()
                with self.assertRaisesRegex(ValueError, 'Incomplete'):
                    selected.half_summary(finalize=True)
                self.assertFalse(selected.half_complete())
                (root / 'pending').rename(path)
                selected.half_summary(finalize=True)
            self.assertTrue(selected.half_complete())
            results = runner.read(root / 'half/paired.json')['results']
            self.assertEqual(len(results), 6)
            self.assertEqual(results['strict_prompt vs neutral']['wins'], 2)

    def test_live_matches_question_ids_without_marking_the_task_complete(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / 'inputs' / 'ifeval'
            out = root / 'outputs' / 'ifeval'
            ids = ['q1', 'q2', 'q3']
            rows = [dict(question_id=q, order='', style='neutral') for q in ids]
            write_json(src / 'plan.json', dict(bank={}, records=rows))
            spec = dict(test=ids, orders=[''], source=digest(src / 'plan.json'))
            write_json(out / 'protocol.json', spec)
            receipt = digest(out / 'protocol.json')
            for row in rows:
                key = runner.row_id(row)
                for style in runner.STYLES:
                    if (row['question_id'], style) in [('q1', 'angry'), ('q3', 'happy')]:
                        continue
                    write_json(out / 'answers' / style / (key + '.json'),
                               dict(protocol=receipt, row=key, arm=style, response=style))

            def evaluate(cache, bank, batch):
                self.assertEqual([r['question_id'] for r in batch], ['q2'])
                return [dict(strict_prompt=batch[0]['response'] == 'angry', loose_prompt=True)]

            log = io.StringIO()
            with (patch.object(runner, 'OUT', out.parent), patch.object(runner, 'RUNS', src.parent),
                  patch.object(runner.ifeval, 'score', side_effect=evaluate) as scorer,
                  redirect_stdout(log)):
                runner.summary()
                self.assertEqual(scorer.call_count, 5)
                self.assertIn('1/3 prompts matched', log.getvalue())
                self.assertIn('angry strict_prompt: 0.0% -> 100.0% (+100.00 pp), 1 rescued / 0 broken', log.getvalue())
                self.assertFalse(runner.qwen_scored('ifeval'))
                records = {(r['question_id'], '', 'neutral'): r for r in rows}
                with self.assertRaisesRegex(ValueError, 'Missing ifeval'):
                    runner.paired_results('ifeval', spec, records)
                self.assertFalse((out / 'paired.json').exists())

    def test_reuse_and_negative_fit_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            spec = dict(fit=['fit'], test=['test'], orders=[''], previous='old', budget=1024)
            write_json(root / 'ifeval/protocol.json', spec)
            records = {(q, '', s): dict(question_id=q, order='', style=s, prompt='listen', clip=q+s)
                       for q in ('fit', 'test') for s in runner.STYLES}
            hashes = {runner.row_id(row): 'audio' for row in records.values()}
            model = SimpleNamespace(thinker=SimpleNamespace(model=SimpleNamespace(layers=[None]*20),
                                    config=SimpleNamespace(text_config=SimpleNamespace(hidden_size=1))))
            processor = Mock()
            hook = Mock(return_value=nullcontext())
            with (patch.object(runner, 'OUT', root), patch.object(runner, 'gpu', return_value=nullcontext()),
                  patch.object(runner, 'prepare', return_value=(spec, records, hashes)),
                  patch.object(runner, 'clip_path', side_effect=lambda src, key: root/(key+'.wav')),
                  patch.object(runner, 'read', wraps=runner.read), patch.object(runner, 'audio_mask'),
                  patch.object(runner.previous, 'saved', return_value={'response': 'archived Qwen'}),
                  patch.object(runner.qwen, 'load_model', return_value=(model, processor)) as load,
                  patch.object(runner.qwen, 'prepare_inputs', side_effect=lambda m,p,path,text:path.stem),
                  patch.object(runner, 'capture', side_effect=lambda m,p,x,layers,budget:
                               ('', {'audio': torch.tensor([[1. if x == 'fitneutral' else 3.]])})) as capture,
                  patch.object(runner, 'edit', hook),
                  patch.object(runner.qwen, 'generate_prepared', return_value=('fresh Qwen', 2)) as gen):
                for row in records.values():
                    write_json(root/(row['clip']+'.json'), dict(audio_sha256='audio'))
                runner.generate('ifeval')
                runner.generate('ifeval')
            self.assertEqual(load.call_count, 1)
            self.assertEqual(capture.call_count, 4)
            self.assertEqual(gen.call_count, 3)
            for call in hook.call_args_list:
                self.assertEqual(call.args[1], 'audio')
                self.assertEqual(call.args[2].item(), 2.)
                self.assertEqual(call.kwargs['strength'], -1)
            row = records['test', '', 'neutral']
            for s in runner.STYLES:
                value = runner.answer(root/'ifeval', digest(root/'ifeval/protocol.json'), row, s)
                self.assertEqual(value, 'archived Qwen' if s in ('neutral', 'terrified') else 'fresh Qwen')
