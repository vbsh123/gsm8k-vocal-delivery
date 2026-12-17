from contextlib import nullcontext, redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

import diffa_livebench_steering as run
from v2.utils import digest, lock, write_json


class LiveSteeringTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.live = self.root / 'november'
        self.queue = self.root / 'followup'
        for module, key, value in [(run, 'OUT', self.queue/'livebench'), (run.natural, 'RUN', self.live),
                                   (run.queue, 'OUT', self.queue), (run.queue, 'GATE', self.root/'gate')]:
            p = patch.object(module, key, value)
            p.start()
            self.addCleanup(p.stop)

    def test_grid(self):
        jobs = run.jobs()
        self.assertEqual(len(jobs), 4)
        self.assertEqual({a.emotion for a in jobs}, set(run.queue.EMOTIONS))
        self.assertTrue(all(a.source == a.target == 'livebench' and a.strength == 1
                            and a.style == 'neutral' for a in jobs))

    def test_only_one_stage_and_no_transfer_in_summary(self):
        write_json(run.OUT / 'protocol.json', {})
        with patch.object(run.subprocess, 'run') as child, redirect_stdout(io.StringIO()) as log:
            run.followup()
            run.summary()
        child.assert_called_once()
        self.assertEqual(child.call_args.args[0][-1], 'target')
        self.assertEqual(run.read(run.OUT / 'completed.json')['arms'], 4)
        lines = [line for line in log.getvalue().splitlines() if 'answers,' in line]
        self.assertEqual(len(lines), 17)
        self.assertEqual(lines[-1], 'LiveBench x1 livebench: 0/400 answers, 0/4 scored')

    def test_replace_targets_only_the_previous_combined_launcher_after_preflight(self):
        with (patch.object(run, 'reference', side_effect=[ValueError('controls'), {}, {}]),
              patch('diffa_ifeval_active_2k.stop_session') as stop,
              patch('diffa_multiarith_angry_gap.start') as start):
            with self.assertRaises(ValueError):
                run.launch(replace=True)
            run.launch()
            stop.assert_not_called()
            run.launch(replace=True)
            stop.assert_called_once_with(run.OUT, ['-u', str(run.ROOT / 'diffa_livebench_steering.py'), 'run'])
            self.assertEqual(start.call_count, 2)

    def test_existing_controls_and_split(self):
        styles = list(run.natural.STYLES)
        bank = {f'{t}-{i}': dict(task=t, prompt=f'p-------{t}-{i}-------q', date=run.livebench.NOVEMBER)
                for t in run.livebench.TASKS for i in range(50)}
        records = [dict(question_id=q, order='', style=s) for q in bank for s in styles]
        write_json(self.live/'plan.json', dict(benchmark='livebench', model='diffa', placement='flipped',
                   budget=1024, styles=styles, requests={}, bank=bank, records=records))
        for folder in [self.live, self.queue/'ifbench']:
            write_json(folder/'model.json', dict(checkpoint='model', budget=1024))
        sha = digest(self.live/'plan.json')
        scores = self.live/'natural/scores.jsonl'
        scores.parent.mkdir()
        rows = [json.dumps(dict(record=r, metrics=dict(strict_prompt=True, strict_instructions=[True],
                           livebench=1.), plan_sha256=sha,
                           audio_sha256=run.natural.flipped_budget.WAV_HASHES[r['style']])) for r in records]
        scores.write_text('\n'.join(rows))
        ref = run.reference()
        self.assertEqual(len(ref['scores']), 1000)
        self.assertEqual(len(ref['split']['test_ids']), 100)
        self.assertEqual(ref['split']['test_ids'], run.livebench.split(bank)['test'])
        scores.write_text('\n'.join(rows[:-1]))
        with self.assertRaisesRegex(ValueError, 'Complete LiveBench'):
            run.reference()

    def test_x1_reuses_completed_edits(self):
        styles = list(run.natural.STYLES)
        recs = [dict(question_id=q, style='neutral', order='', clip='clip', prompt=q) for q in ('f', 't')]
        write_json(self.live/'plan.json', dict(records=recs, bank={}, budget=1024,
                   requests={'clip': dict(style='neutral')}))
        write_json(self.live/'model.json', dict(budget=1024))
        write_json(run.OUT/'protocol.json', {})
        ref = dict(split={'test_ids':['t']}, checkpoint='model',
                   scores={run.experiment.row_id(recs[1]):dict(livebench=0., strict_prompt=False,
                                                              strict_instructions=[False])})
        metrics = [dict(livebench=1., strict_prompt=True, strict_instructions=[True])]
        with (patch.object(run, 'reference', return_value=ref), patch.object(run.queue, 'reference', return_value={}),
              patch.object(run, 'vector', return_value=({'direction':torch.ones(2)},'sha')),
              patch.object(run.queue, 'gpu', return_value=nullcontext()),
              patch.object(run.queue, 'clip_path', return_value=self.live/'plan.json'),
              patch.dict(run.natural.flipped_budget.WAV_HASHES, neutral=digest(self.live/'plan.json')),
              patch.object(run.livebench, 'score', return_value=metrics) as score,
              patch('v2.diffa.Diffa') as model, redirect_stdout(io.StringIO())):
            model.return_value.settings = dict(budget=1024)
            model.return_value.generate.return_value = dict(response='answer')
            for _ in range(2):
                run.target_run()
            self.assertEqual(model.return_value.generate.call_count, len(styles)-1)
            self.assertEqual(score.call_count, 4)
            self.assertEqual({call.args[1] for call in model.return_value.generate.call_args_list}, {'t'})

    def test_handoff_interrupt_and_resume(self):
        order = []
        flag = self.queue / 'priority.requested'
        def check():
            self.assertTrue(flag.exists())
            with self.assertRaises(BlockingIOError), lock(run.queue.GATE):
                pass
            order.append('live')
            if order.count('live') == 1:
                raise RuntimeError('simulated interruption')

        with (patch.object(run, 'reference'), patch.object(run, 'followup', side_effect=check),
              patch.object(run.queue, 'prepare'), patch('diffa_ifeval_active_2k.stop_session'),
              patch.object(run.subprocess, 'run', side_effect=lambda *a, **k: order.append('original')),
              patch.object(run.queue.overnight, 'start', side_effect=lambda *a: order.append('2k')),
              redirect_stdout(io.StringIO())):
            with self.assertRaisesRegex(RuntimeError, 'interruption'):
                run.worker()
            self.assertTrue(flag.exists())
            self.assertEqual(order, ['original']*16 + ['live'])
            run.worker()
            self.assertFalse(flag.exists())
            self.assertEqual(order, ['original']*16 + ['live', 'live'])

    def test_skip_ifbench_excludes_both_transfer_directions_and_preserves_answers(self):
        q = run.queue
        saved = next(q.arms('halves', 'ifbench')).folder / 'answers/example.json'
        write_json(saved, dict(response='keep'))
        expected = set(q.TASKS) - {'ifbench'}
        with (patch.object(run, 'reference'), patch('diffa_multiarith_angry_gap.start'),
              patch('diffa_ifeval_active_2k.stop_session') as stop, patch.object(q, 'prepare'),
              patch.object(q.overnight, 'start') as two_k, patch.object(run, 'followup') as live,
              patch.object(run.subprocess, 'run') as child, redirect_stdout(io.StringIO()) as log):
            run.launch(replace=True, skip_ifbench=True)
            stop.assert_called_once_with(run.OUT, ['-u', str(run.ROOT / 'diffa_livebench_steering.py'), 'run'])
            run.worker()
            children = [c.args[0] for c in child.call_args_list]
            self.assertEqual(len(children), 12)
            self.assertEqual({cmd[-2] for cmd in children}, expected)
            self.assertTrue(all(cmd[-1] == '--skip-ifbench' for cmd in children))
            self.assertEqual(q.read(q.completion(True))['arms'], 144)
            self.assertFalse(q.completion(False).exists())
            self.assertEqual(q.read(saved), dict(response='keep'))
            live.assert_called_once()
            two_k.assert_not_called()
            run.summary()
            self.assertIn('cross-task ifeval: 0/2168 answers, 0/8 scored', log.getvalue())
            self.assertNotIn('halves ifbench:', log.getvalue())
            self.assertIn('LiveBench x1 livebench: 0/400', log.getvalue())
            run.launch()
            run.worker()
            self.assertEqual(child.call_count, 12)
            run.launch(skip_ifbench=False)
            self.assertFalse((run.OUT / 'skip-ifbench').exists())
            run.worker()
            self.assertEqual(child.call_count, 28)
            self.assertEqual(q.read(q.completion(False))['arms'], 208)
            two_k.assert_not_called()

    def test_filtered_target_never_imports_ifbench_directions(self):
        q = run.queue
        with (patch.object(q, 'direction') as direction, patch.object(q, 'run_jobs') as jobs):
            for phase in q.PHASES:
                q.target_run(phase, 'ifbench', skip_ifbench=True)
            jobs.assert_not_called()
            direction.assert_not_called()
            q.target_run('cross-task', 'mathif', skip_ifbench=True)
            batch = jobs.call_args.args[3]
            self.assertEqual(len(batch), 8)
            self.assertEqual({a.source for a in batch}, {'ifeval', 'pbif'})
            self.assertEqual({c.args[0] for c in direction.call_args_list}, {'ifeval', 'pbif'})

    def test_no_change_without_replace_when_worker_holds_lease(self):
        with (patch.object(run, 'reference'), lock(run.OUT / 'start.lock'),
              patch('diffa_multiarith_angry_gap.start') as start):
            with self.assertRaisesRegex(RuntimeError, '--replace'):
                run.launch(skip_ifbench=True)
            start.assert_not_called()
            self.assertFalse((run.OUT / 'skip-ifbench').exists())
