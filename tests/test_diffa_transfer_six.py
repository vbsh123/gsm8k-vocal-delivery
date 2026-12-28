from contextlib import nullcontext
from itertools import permutations
from pathlib import Path
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import diffa_transfer_six as six


class CrossTask(unittest.TestCase):
    @unittest.skipUnless(sys.platform == 'linux', 'Vox uses Linux process metadata')
    def test_replace_only_resume_with_launch_lock(self):
        with TemporaryDirectory() as tmp, patch.object(six, 'ROOT', Path(tmp)), \
                patch.object(six, 'PORT', Path(tmp)), patch.object(six, 'OUT', Path(tmp)):
            script = Path(tmp)/'resume_six.py'
            script.write_text('import time; time.sleep(30)')
            cmd = [sys.executable, '-u', str(script), 'run']
            with (Path(tmp)/'launch.lock').open('a') as lock:
                other = subprocess.Popen(cmd, cwd=tmp)
                worker = subprocess.Popen(cmd, cwd=tmp, pass_fds=(lock.fileno(),))
                try:
                    six.replace_resume()
                    self.assertEqual(worker.wait(timeout=3), -signal.SIGTERM)
                    self.assertIsNone(other.poll())
                finally:
                    for proc in (worker, other):
                        if proc.poll() is None:
                            proc.terminate()
                        proc.wait()

    def test_split_keeps_fits_together_and_prioritizes_gsm8k(self):
        vox, kimi = six.assigned('vox'), six.assigned('kimi')
        self.assertEqual([len(vox), len(kimi)], [67, 29])
        self.assertCountEqual(vox + kimi, list(six.schedule()))
        self.assertEqual(six.assigned(None), list(six.schedule()))
        self.assertEqual(sum(six.SIZES[j.target] for j in kimi), 8676)
        self.assertFalse({(j.source, j.first) for j in vox} & {(j.source, j.first) for j in kimi})
        self.assertTrue(all(j in vox for j in list(six.schedule())[:35]))
        self.assertEqual([j.source for j in kimi[:3]], list(six.mix.TASKS))
        self.assertTrue(all(j.target == 'gsm8k' and j.first == 'terrified' for j in kimi[:3]))
        self.assertTrue(all(j.target == 'gsm8k' and j.first == 'sad' for j in vox[6:9]))

    def test_handoff_refuses_overlap_or_host_change(self):
        with TemporaryDirectory() as tmp, patch.object(six, 'OUT', Path(tmp)):
            path = six.OUT/six.assigned('kimi')[0].name/'answers'/'001.json'
            six.write_json(path, {})
            with self.assertRaisesRegex(ValueError, 'Already started'):
                six.check_assignment('vox', save=True)
            six.check_assignment('kimi', save=True)
            six.check_assignment('kimi', save=True)
            for host in (None, 'vox'):
                with self.assertRaisesRegex(ValueError, 'kimi-split'):
                    six.check_assignment(host, save=True)

    def test_mathif_timeout_retains_answers_for_scoring_retry(self):
        arm = six.mix.Arm('mathif', 'gsm8k', 'happy')
        data = {'mathif': dict(rows=[dict(question_id='q', prompt='q', order='')],
                               bank={}, controls={'neutral': [dict(hard=False)]})}
        model = Mock()
        model.steer.side_effect = lambda *_: nullcontext()
        model.generate.return_value = {'response': 'reply'}
        with TemporaryDirectory() as tmp, patch.object(six.mix, 'OUT', Path(tmp)), \
                patch.object(six.mix, 'evaluate', six.evaluate), \
                patch.object(six.mix.Arm, 'vector', return_value=None), \
                patch.object(six.subprocess, 'run', side_effect=six.subprocess.TimeoutExpired('grade', 300)) as child:
            with self.assertRaises(six.GradingTimeout):
                six.mix.run_arm(arm, data, 'stamp', model, exclude=set())
            self.assertEqual(child.call_args.kwargs['timeout'], 300)
            folder = Path(tmp)/arm.name
            self.assertTrue((folder/'answers/001.json').exists())
            self.assertFalse((folder/'paired-summary.json').exists())
            self.assertFalse((folder/'scores.jsonl').exists())
            child.side_effect = None
            child.return_value.stdout = '[{"hard": true, "soft": 1.0, "correct": false}]'
            six.mix.run_arm(arm, data, 'stamp', None, exclude=set())
            self.assertEqual(model.generate.call_count, 1)
            self.assertTrue((folder/'paired-summary.json').exists())

    def test_crash_is_deferred_and_retry_runs_last_without_gpu(self):
        arm = six.mix.Arm('mathif', 'gsm8k', 'happy')
        next_arm = six.mix.Arm('pbif', 'gsm8k', 'happy')
        jobs = [arm, next_arm]
        calls = []

        def generate(pending, *args):
            self.assertEqual(pending, [next_arm])
            args[-1](next_arm, 'gpu')

        def run_arm(job, tasks, stamp, model, **kwargs):
            calls.append((job, model))
            if job == arm:
                six.grade_mathif({}, [{}])

        crash = subprocess.CalledProcessError(-signal.SIGSEGV, ['grader'])
        with TemporaryDirectory() as tmp, patch.object(six, 'OUT', Path(tmp)), \
                patch.object(six, 'prepare', return_value=({}, {'neutral': 'wav'}, {}, {}, 'stamp')), \
                patch.object(six, 'check_assignment'), patch.object(six, 'progress', return_value=jobs), \
                patch.object(six, 'generate', side_effect=generate) as gpu, \
                patch.object(six.mix, 'run_arm', side_effect=run_arm), \
                patch.object(six.subprocess, 'run', side_effect=crash):
            for i in range(1, 211):
                six.write_json(six.OUT/arm.name/'answers'/f'{i:03}.json', {})
            with self.assertRaisesRegex(SystemExit, arm.name):
                six.run('vox')
            self.assertEqual(calls, [(next_arm, 'gpu'), (arm, None)])
            jobs.pop()
            with self.assertRaisesRegex(SystemExit, arm.name):
                six.run('vox')
            self.assertEqual(gpu.call_count, 1)

    def test_failed_grader_does_not_interrupt_generation_or_mark_complete(self):
        arm = six.mix.Arm('mathif', 'gsm8k', 'happy')
        next_arm = six.mix.Arm('pbif', 'gsm8k', 'happy')
        def generate(pending, *args):
            for job in pending:
                args[-1](job, 'gpu')
        def run_arm(job, *args, **kwargs):
            if job == arm:
                six.grade_mathif({}, [{}])
        with TemporaryDirectory() as tmp, patch.object(six, 'OUT', Path(tmp)), \
                patch.object(six, 'prepare', return_value=({}, {'neutral': 'wav'}, {}, {}, 'stamp')), \
                patch.object(six, 'check_assignment'), patch.object(six, 'progress', return_value=[arm, next_arm]), \
                patch.object(six, 'generate', side_effect=generate), \
                patch.object(six.mix, 'run_arm', side_effect=run_arm) as worker, \
                patch.object(six.subprocess, 'run', side_effect=subprocess.CalledProcessError(-11, ['grader'])):
            with self.assertRaisesRegex(SystemExit, arm.name):
                six.run('vox')
            self.assertEqual([c.args[0] for c in worker.call_args_list], [arm, next_arm])
            self.assertFalse((six.OUT/arm.name/'paired-summary.json').exists())

    def test_malformed_child_output_does_not_count_as_wrong_answers(self):
        for text in ('', '[]', '[{}]'):
            with patch.object(six.subprocess, 'run', return_value=Mock(stdout=text)), \
                    self.assertRaises(six.MathIFGradingError):
                six.grade_mathif({}, [{}])

    def test_coverage_and_no_repeated_transfers(self):
        old = six.mix.schedule('transfer', '1/1')
        new = list(six.schedule())
        self.assertEqual(len(new), 96)
        self.assertEqual(sum(six.SIZES[j.target] for j in new), 28848)
        self.assertNotIn('gsm1k', six.SIZES)
        self.assertEqual({(j.source, j.target, j.first) for j in old+new},
                         {(s,t,e) for s,t in permutations(six.SIZES, 2) for e in six.mix.STYLES})

    def test_arithmetic(self):
        self.assertTrue(all(six.arithmetic('1234', 'First 12. Then #### 1,234').values()))
        self.assertTrue(six.arithmetic('-3', 'final -3')['flexible-numeric'])
        self.assertFalse(six.arithmetic('-3', 'final -3')['format-compliant'])
        self.assertFalse(six.arithmetic('4', '#### 3 and then 4')['strict-match'])
        self.assertFalse(any(six.arithmetic('4', '').values()))

    def test_source_target_overlap_and_resume(self):
        arm = six.mix.Arm('mathif','gsm8k','happy')
        data = {'gsm8k':dict(vectors={'happy':dict(values=[1]*4096)}),
                'mathif':dict(rows=[dict(question_id=q, prompt=q, order='', style='neutral')
                                     for q in ('a','b','c')],
                              controls={'neutral':[dict(hard=False)]*3})}
        model = Mock()
        model.steer.side_effect = lambda *_: nullcontext()
        model.generate.return_value = {'response':'reply'}
        with TemporaryDirectory() as tmp, patch.object(six.mix,'OUT',Path(tmp)), \
                patch.object(six.mix,'evaluate',return_value=[dict(hard=x) for x in (True,False,False)]):
            for _ in range(2):
                six.mix.run_arm(arm,data,'r',model,exclude={'a'})
            result = six.read(Path(tmp)/arm.name/'paired-summary.json')['comparisons']
            self.assertEqual(model.generate.call_count,3)
            self.assertEqual(result['neutral'][0]['n'],3)
            self.assertEqual(result['neutral-disjoint'][0]['n'],2)
            self.assertEqual(result['neutral-disjoint'][0]['wins'],0)
            self.assertEqual(six.normalized('A b? Let\'s think step by step.'),six.normalized('a  b?'))
