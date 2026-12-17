import io
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

import kimi_spoken_divergence as run
from v2.utils import digest, write_json


class Sampler:
    def sample_text_logits(self, logits):
        return logits.argmax(-1)


class Layer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1))

    def forward(self, h):
        return (h,)


class Decoder:
    budget = 1024
    settings = {}

    def __init__(self):
        self.layers = [Layer() for _ in range(28)]
        self.calls = []

    def generate(self, style, question):
        self.calls.append((style, question))
        tokens = []
        for i in range(min(self.budget, 4)):
            h = torch.zeros(1, 3, 3)
            h[0, -1, int(style != 'neutral' and i == 1 and question != 'same')] = 10
            for j, layer in enumerate(self.layers):
                h[0, -1, 2] = (j+1) * (i+1) if style != 'neutral' else 0
                h = layer(h)[0]
            assert not h[:, :-1].any()
            tokens.append(Sampler().sample_text_logits(h[0, -1, :2]).item())
        return dict(response=str(tokens), response_tokens=len(tokens))


def cohort(task, root, budget):
    assert budget == 1024
    orders = ['tau+1', 'tau-1'] if task == 'pbif' else ['']
    inputs = {(q, o, s): dict(record=dict(question_id=q, order=o, style=s), response='2k archive')
              for q in ['same', 'different', 'test'] for o in orders for s in run.spoken.ARMS}
    return ['same', 'different'], ['test'], orders, {}, 'plan', 'scores', inputs


class FollowupTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.old = root / 'l12'
        self.log = io.StringIO()
        for manager in (patch.object(run, 'OUT', root / 'out'),
                        patch.object(run.sweep, 'OUT', root / 'sweep'),
                        patch.object(run.spoken, 'RUNS', root / 'inputs'),
                        patch.object(run.spoken, 'output_root', return_value=self.old),
                        patch.object(run.spoken, 'spoken_cohort', cohort),
                        patch.object(run.sweep.overnight, 'WIDTH', 3),
                        patch.object(run, 'checked_input', side_effect=lambda _, a:
                                     (a['record']['style'], a['record']['question_id'])),
                        redirect_stdout(self.log), redirect_stderr(self.log)):
            manager.__enter__()
            self.addCleanup(manager.__exit__, None, None, None)
        self.model = Decoder()

    def test_jobs_and_cli(self):
        self.assertEqual(run.JOBS[:2], (('mathif', 'angry'), ('pbif', 'angry')))
        self.assertEqual(run.JOBS[2:], tuple((t, s) for s in ('happy', 'sad', 'terrified')
                                             for t in ('ifeval', 'mathif', 'pbif')))
        with patch.object(run, 'start') as start:
            for args in ([], ['--layer', '1'], ['--strength', '2'], ['--layer', '28', '--strength', '2'],
                         ['--layer', '1', '--strength', 'nan']):
                with self.assertRaises(SystemExit):
                    run.main(['start', *args])
            run.main(['check'])
            start.assert_not_called()
            run.main(['start', '--layer', '22', '--strength', '1.5'])
            start.assert_called_once_with(22, 1.5)
        self.assertEqual(run.folder(1, 1), run.folder(1, 1.0))
        self.assertNotEqual(run.folder(1, 1), run.folder(1, -1))

    def test_fit_at_first_difference_all_predictions_and_resume(self):
        prepared = run.prepare('mathif')
        args = (self.model, Sampler, 'mathif', 'sad', 22, 1.5, prepared)
        original = run.sweep.collect
        def interrupt(model, sampler, clips):
            if clips[0][1] == 'different':
                raise InterruptedError
            return original(model, sampler, clips)
        with patch.object(run.sweep, 'collect', side_effect=interrupt), self.assertRaises(InterruptedError):
            run.generate_arm(*args)
        self.model.calls.clear()
        run.generate_arm(*args)
        self.assertNotIn(('neutral', 'same'), self.model.calls)
        self.assertIn(('sad', 'different'), self.model.calls)
        self.assertEqual([s for s, q in self.model.calls if q == 'test'], ['neutral', 'neutral'])
        bank = run.sweep.overnight.tensor(run.OUT / 'mathif/sad/vectors.pt')
        self.assertEqual(bank['count'], 1)
        self.assertEqual(bank['vectors'][22].tolist(), [-10, 10, 46])
        key = next(run.records(*prepared[:2], 'test'))[-1]
        path = run.folder(22, 1.5) / 'mathif/sad/answers/sad' / f'{key}.json'
        self.assertEqual(run.read(path)['response'], '[1, 1, 1, 1]')
        self.model.calls.clear()
        run.generate_arm(*args)
        self.assertFalse(self.model.calls)
        run.generate_arm(self.model, Sampler, 'mathif', 'sad', 21, 2, prepared)
        self.assertEqual(self.model.calls, [('neutral', 'test')])
        self.assertFalse(any(l._forward_hooks for l in self.model.layers))
        write_json(path, dict(run.read(path), protocol='wrong'))
        with self.assertRaises(ValueError):
            run.generate_arm(*args)

    def test_pbif_neutral_reuse_and_separate_order_scores(self):
        prepared = run.prepare('pbif')
        spec, inputs, _ = prepared
        path = self.old / 'pbif/protocol.json'
        write_json(path, spec)
        key = next(run.records(spec, inputs, 'test'))[-1]
        write_json(path.parent / 'answers/neutral' / f'{key}.json',
                   dict(key=key, protocol=digest(path), arm='neutral', response='reused'))
        run.generate_arm(self.model, Sampler, 'pbif', 'angry', 17, 1, prepared)
        self.assertEqual(self.model.calls.count(('neutral', 'test')), 3)
        write_json(run.spoken.RUNS / 'pbif/plan.json', dict(bank={}))
        def scorer(cache, bank, rows):
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]['response'], 'reused' if rows[0]['order'] == 'tau+1' else '[0, 0, 0, 0]')
            return [dict(all_seven=False, constraints=0), dict(all_seven=True, constraints=1)]
        with (patch.object(run.spoken.TASKS['pbif'], 'score', side_effect=scorer),
              patch.object(run, 'paired_mean', return_value=dict(gain_pp=100, ci95_pp=None, p=None))):
            results = run.score('pbif', 'angry', 17, 1, final=True)
        self.assertEqual(run.completed('pbif', 'angry', 17, 1), results)
        self.assertEqual(len(results), 4)
        self.assertEqual(results['tau+1 all_seven']['wins'], 1)
        self.assertEqual(results['tau-1 constraints']['n'], 1)
        write_json(path, dict(spec, budget=2048))
        with self.assertRaises(ValueError):
            run.neutral_source(spec)

    def test_sweep_ifeval_arm_and_controls_read_only(self):
        prepared = run.prepare('ifeval')
        spec = prepared[0]
        root = run.sweep.OUT
        cfg = dict(spec, splits=dict(fit=spec['fit'], test=spec['test']), input_plan='plan', target='angry')
        write_json(root / 'protocol.json', cfg)
        arms = run.sweep.layer_plan('divergence-all-x2')
        write_json(root / 'selection.json', dict(protocol=digest(root / 'protocol.json'),
                                                winner='divergence-all-x2', arms=arms))
        receipt = digest(root / 'selection.json')
        write_json(root / 'test/paired.json', dict(protocol=receipt, ids=['test'], arms=arms,
                                                 results={'divergence-all-L21-x2': 'two'}))
        write_json(root / 'test/neutral/test.json', dict(protocol=receipt, arm='neutral', q='test', response='old'))
        self.assertEqual(run.prior_ifeval(spec, 21, 2), 'two')
        self.assertIsNone(run.prior_ifeval(spec, 21, 1.5))
        self.assertIsNone(run.prior_ifeval(spec, 21, 1))
        arms = run.sweep.layer_plan('divergence-all-x1')
        write_json(root / 'test-x1/protocol.json', dict(selection=receipt, arms=arms,
                                                        x2=digest(root / 'test/paired.json')))
        write_json(root / 'test-x1/paired.json', dict(protocol=digest(root / 'test-x1/protocol.json'),
                                                    ids=['test'], arms=arms, results={'divergence-all-L21-x1': 'one'}))
        self.assertEqual(run.prior_ifeval(spec, 21, 1), 'one')
        with self.assertRaises(ValueError):
            run.generate_arm(self.model, Sampler, 'ifeval', 'angry', 21, 1, prepared)
        run.generate_arm(self.model, Sampler, 'ifeval', 'happy', 21, 1, prepared)
        self.assertEqual(self.model.calls.count(('neutral', 'test')), 1)
        self.assertFalse((root / 'test/happy').exists())
        self.assertEqual(run.neutral_source(spec)[0]('test', None), 'old')
        with self.assertRaises(ValueError):
            run.prior_ifeval(dict(spec, test=['other']), 21, 2)

    def test_queue_locks_and_argument_forwarding(self):
        with (patch.object(run, 'HANDOFF', self.old), patch.object(run, 'summary') as report,
              patch.object(run.subprocess, 'run') as invoke):
            def check_locks(*args, **kwargs):
                for path in (run.sweep.OUT / 'test-x1/worker.lock', run.sweep.OUT / 'worker.lock',
                             self.old / 'queue.lock'):
                    with self.assertRaises(BlockingIOError), run.lock(path):
                        self.fail('Worker started without holding its locks')
            invoke.side_effect = check_locks
            run.worker(14, -0.5)
            self.assertEqual(invoke.call_args.args[0], [run.KIMI_PYTHON, '-u', run.SCRIPT, 'generate',
                                                       '--layer', '14', '--strength', '-0.5'])
            report.assert_called_once_with(14, -0.5)

    def test_summary_live_and_final_across_jobs(self):
        for t in run.TASKS:
            write_json(run.spoken.RUNS / t / 'plan.json', dict(bank={}))
            def scorer(cache, bank, rows, task=t):
                return [dict.fromkeys(run.spoken.METRICS[task], row['response'] == '[1, 1, 1, 1]')
                        for row in rows]
            manager = patch.object(run.spoken.TASKS[t], 'score', side_effect=scorer)
            manager.start()
            self.addCleanup(manager.stop)
        for task, style in run.JOBS:
            run.generate_arm(self.model, Sampler, task, style, 5, 1, run.prepare(task))
            if style == 'angry' and task == 'mathif':
                run.summary(5, 1)
                self.assertIn('correct N=1: neutral 0.0% -> 100.0%', self.log.getvalue())
                self.assertIsNone(run.completed(task, style, 5, 1))
            run.score(task, style, 5, 1, final=True)
        with patch.object(run, 'score', side_effect=AssertionError('Unnecessary rescore')):
            run.summary(5, 1)
        self.assertIn('ifeval angry skipped', self.log.getvalue())
        self.assertIn('pbif terrified · fit 4/4 · edits 2/2 (100.0%)', self.log.getvalue())

    def test_two_layer_queue_holds_both_leases_and_forwards_order(self):
        with (patch.object(run, 'SCORER', run.SCRIPT), patch.object(run, 'KIMI_PYTHON', run.SCRIPT),
              patch.object(run.subprocess, 'Popen') as launch):
            def inspect(command, **kwargs):
                self.assertEqual(len(kwargs['pass_fds']), 2)
                for layer in (22, 26):
                    with self.assertRaises(BlockingIOError), run.lock(run.folder(layer, 1) / 'worker.lock'):
                        self.fail('Layer was not reserved')
                self.assertEqual(command[3:], ['worker', '--layer', '22', '--strength', '1.0',
                                                '--then-layer', '26'])
                return type('Process', (), dict(pid=17))()
            launch.side_effect = inspect
            args = ['start', '--layer', '22', '--strength', '1', '--then-layer', '26']
            with run.lock(run.folder(26, 1) / 'worker.lock'):
                run.main(args)
                launch.assert_not_called()
            run.main(args)
            launch.assert_called_once()
            with self.assertRaises(SystemExit):
                run.main(args[:-1] + ['22'])
            with patch.object(run, 'summary') as report:
                run.main(['summary', *args[1:]])
                self.assertEqual([a.args for a in report.call_args_list], [(22, 1), (26, 1)])

    def test_separate_layers_reuse_fit_and_stop_on_missing_scores(self):
        from contextlib import nullcontext
        import sys
        from types import SimpleNamespace
        for t in run.TASKS:
            write_json(run.spoken.RUNS / t / 'plan.json', dict(bank={}))
            def scorer(cache, bank, rows, task=t):
                return [dict.fromkeys(run.spoken.METRICS[task], bool(i % 2)) for i in range(len(rows))]
            manager = patch.object(run.spoken.TASKS[t], 'score', side_effect=scorer)
            manager.start()
            self.addCleanup(manager.stop)
        seen = []
        def score_cmd(cmd, **kwargs):
            self.assertNotIn('--then-layer', cmd)
            seen.append((int(cmd[5]), cmd[9], cmd[11]))
            run.main(cmd[3:])
        with (patch.object(run, 'gpu', nullcontext), patch.object(run.sweep.fit, 'Kimi', return_value=self.model),
              patch.dict(sys.modules, {'kimia_infer.utils.sampler': SimpleNamespace(KimiASampler=Sampler)}),
              patch.object(run.subprocess, 'run') as invoke,
              patch.object(run.sweep, 'collect', wraps=run.sweep.collect) as collect):
            with self.assertRaisesRegex(RuntimeError, 'L22 did not finish scoring'):
                run.generate(22, 1, 26)
            self.assertFalse(run.folder(26, 1).exists())
            invoke.side_effect = score_cmd
            run.generate(22, 1, 26)
            self.assertEqual(seen, [(l, t, s) for l in (22, 26) for t, s in run.JOBS])
            self.assertEqual(collect.call_count, sum(4 if t == 'pbif' else 2 for t, s in run.JOBS))
            self.assertEqual(self.model.calls.count(('neutral', 'test')), 4 + 2 * (3 + 4 + 8))
