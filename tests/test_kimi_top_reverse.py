import io
import sys
import subprocess
import time
import unittest
from contextlib import ExitStack, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import kimi_top_reverse as job
from v2.utils import lock


class Handoff(unittest.TestCase):
    def setUp(self):
        ctx = ExitStack()
        self.addCleanup(ctx.close)
        root = Path(ctx.enter_context(TemporaryDirectory())).resolve()
        self.script = root / 'divergence_strengths.py'
        self.script.write_text("""
import fcntl, subprocess, sys, time
def hold(path):
    f = open(path, 'a')
    fcntl.flock(f, fcntl.LOCK_EX)
    return f
if sys.argv[2] == 'worker':
    lease = hold('outputs/strengths/worker.lock')
    result = subprocess.run([sys.executable, '-u', __file__, 'kimi', 'generate'])
    sys.exit(0 if result.returncode == -15 else 1)
else:
    gpu = hold('outputs/jenny-task-vectors.lock')
    time.sleep(6)
""")
        (root / 'outputs/strengths').mkdir(parents=True)
        ctx.enter_context(patch.multiple(job, ROOT=root, OUT=root/'reverse',
                                        LEASE=root/'outputs/strengths/worker.lock'))
        ctx.enter_context(patch.multiple(job.k, KIMI_PYTHON=Path(sys.executable),
                                        SCORER=Path(sys.executable), HANDOFF=root/'queue'))
        ctx.enter_context(patch.object(job.strengths, 'SCRIPT', self.script))
        ctx.enter_context(patch('kimi_livebench_natural.completed', return_value=True))

    def test_resume_on_failure(self):
        def resume(*args):
            self.assertFalse(job.active())
            self.lease = lock(job.LEASE)
            self.lease.__enter__()
            self.addCleanup(self.lease.__exit__, None, None, None)
        with subprocess.Popen([sys.executable, '-u', self.script, 'kimi', 'worker'],
                              cwd=job.ROOT, start_new_session=True) as worker:
            limit = time.monotonic() + 3
            while job.generator() is None and time.monotonic() < limit:
                time.sleep(.02)
            self.assertIsNotNone(job.generator())
            with patch.object(job.strengths, 'start', side_effect=resume) as start:
                with self.assertRaisesRegex(ValueError, 'test failure'):
                    with job.priority():
                        self.assertEqual(worker.wait(timeout=2), 0)
                        self.assertTrue(job.active())
                        with lock(job.ROOT/'outputs/jenny-task-vectors.lock'):
                            raise ValueError('test failure')
                start.assert_called_once_with('kimi', job.k)
                self.assertFalse((job.OUT/'resume-strengths').exists())

    def test_idle_machine(self):
        with patch.object(job.strengths, 'start') as start:
            with job.priority():
                self.assertTrue(job.active())
            self.assertFalse(job.active())
            start.assert_not_called()

    def test_launch_lock(self):
        with patch.object(job, 'summary'), patch.object(job, 'done', return_value=False), \
                patch.object(job.subprocess, 'Popen') as run:
            with lock(job.OUT/'worker.lock'):
                job.start()
                run.assert_not_called()
            job.start()
            self.assertEqual(len(run.call_args.kwargs['pass_fds']), 1)

    def test_summary(self):
        def scores(a):
            return dict(strict_prompt=a, loose_prompt=a)
        ids = [str(i) for i in range(254)]
        name = 'divergence-all-L22-x1'
        raw = dict(ids=ids, metrics={'neutral':[scores(i<72) for i in range(254)],
                                     name:[scores(i<81) for i in range(254)]})
        neg = {q:dict(neutral=scores(int(q)<72), edited=scores(int(q)<71)) for q in ids}
        out = io.StringIO()
        with patch.object(job, 'plus', return_value=raw), patch.object(job, 'LAYERS',(22,)), \
                patch.object(job, 'done', return_value=True), redirect_stdout(out), \
                patch.object(job.k, 'read', return_value={'scores':{'':neg}}):
            job.summary()
            self.assertIn('-0.39', out.getvalue())
            self.assertIn('+3.54', out.getvalue())
            neg['0']['neutral'] = scores(False)
            with self.assertRaises(ValueError):
                job.summary()

    def test_live_l23_matches_ids_and_leaves_final_scores_alone(self):
        no = dict(strict_prompt=False, loose_prompt=False)
        yes = dict(strict_prompt=True, loose_prompt=True)
        name = 'divergence-all-L23-x1'
        raw = dict(ids=['a', 'b', 'c'], metrics={'neutral':[no, yes, yes], name:[yes, no, yes]})
        neg = {'c': dict(neutral=yes, edited=no)}
        out = io.StringIO()
        with patch.object(job, 'plus', return_value=raw), patch.object(job, 'done', return_value=False), \
                patch.object(job, 'progress', side_effect=lambda l,x: int(x == -1.5)), \
                patch.object(job.k, 'score', return_value={'':neg}) as score, redirect_stdout(out):
            job.summary(True)
        score.assert_called_once_with('ifeval', 'angry', 23, -1.5, return_scores=True)
        output = ' '.join(out.getvalue().split())
        self.assertIn('1/3 (33.3%) live', output)
        self.assertIn('strict 100.00% 0.00% 100.00%', output)
        self.assertEqual(output.count('0/3 (0.0%) pending'), 3)

    def test_only_missing_layers_generated(self):
        from contextlib import nullcontext
        completed = {22, 26}
        def scored(cmd, **kwargs):
            completed.add(int(cmd[-1]))
        with patch.object(job, 'gpu', nullcontext), patch.object(job.k, 'prepare', return_value='inputs'), \
                patch.object(job, 'done', side_effect=lambda l, x=-1.: l in completed), \
                patch.object(job.k.sweep.fit, 'Kimi') as load, \
                patch.object(job.k, 'generate_arm') as generate, \
                patch.object(job.subprocess, 'run', side_effect=scored):
            job.generate()
            load.assert_called_once_with(1024)
            self.assertEqual([c.args[2:] for c in generate.call_args_list],
                             [('ifeval', 'angry', l, -1., 'inputs') for l in (23, 9)])
            self.assertTrue(all(c.kwargs == {'reuse': True} for c in generate.call_args_list))


    def test_extra_strengths_resume(self):
        from contextlib import nullcontext
        completed = {-1., -1.5}
        def scored(cmd, **kwargs):
            self.assertEqual(cmd[-1], '23')
            completed.add(float(cmd[cmd.index('--strength')+1]))
        with patch.object(job, 'gpu', nullcontext), patch.object(job.k, 'prepare', return_value='inputs'), \
                patch.object(job, 'done', side_effect=lambda layer, x: x in completed), \
                patch.object(job.k.sweep.fit, 'Kimi') as load, \
                patch.object(job.k, 'generate_arm') as generate, \
                patch.object(job.subprocess, 'run', side_effect=scored):
            job.generate(True)
            job.generate(True)
            load.assert_called_once_with(1024)
            self.assertEqual([c.args[2:] for c in generate.call_args_list],
                             [('ifeval', 'angry', 23, x, 'inputs') for x in (-2., -.5)])
            self.assertTrue(all(c.kwargs == {'reuse': True} for c in generate.call_args_list))

    def test_extra_worker_holds_shortlist_lock(self):
        def check(l23):
            self.assertTrue(l23)
            with self.assertRaises(BlockingIOError), lock(job.OUT/'worker.lock'):
                self.fail('overlapping workers')
        with patch.object(job, 'done', return_value=True), patch.object(job, 'run_queue', side_effect=check):
            job.worker(True)
