from hashlib import sha256
import json
from pathlib import Path
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import MagicMock, patch
from zipfile import ZipFile

import torch

import diffa_transfer_six as six
import diffa_vox_native as runner
import diffa_reasoning_extra as extra


class Priority(TestCase):
    @skipUnless(hasattr(signal, 'pidfd_send_signal'), 'Linux hosts only')
    def test_priority_matches_only_vox_with_launch_lock(self):
        with TemporaryDirectory() as tmp, patch.object(runner, 'ROOT', Path(tmp)):
            root = Path(tmp)
            script = root/'diffa_transfer_six.py'
            script.write_text('import time; time.sleep(40)')
            args = [sys.executable, '-u', str(script), 'run', '--host']
            path = root/'launch.lock'
            with path.open('a') as f:
                worker = subprocess.Popen(args+['vox'], cwd=tmp, pass_fds=(f.fileno(),))
                kimi = subprocess.Popen(args+['kimi'], cwd=tmp, pass_fds=(f.fileno(),))
                unlocked = subprocess.Popen(args+['vox'], cwd=tmp)
                try:
                    self.assertTrue(runner.pause_transfer(root, path))
                    self.assertEqual(worker.wait(timeout=5), -signal.SIGTERM)
                    self.assertFalse(runner.pause_transfer(root, path))
                    self.assertIsNone(kimi.poll())
                    self.assertIsNone(unlocked.poll())
                finally:
                    for p in (worker, kimi, unlocked):
                        if p.poll() is None:
                            p.terminate()
                        p.wait()

    def test_no_signal_on_preflight_failure(self):
        with patch.dict(sys.modules, {'src.fast_dllm': MagicMock()}), \
                patch.object(runner, 'read', return_value={'host':'vox'}), \
                patch.object(runner, 'prepare', return_value=[]), \
                patch.object(runner, 'finished', return_value=False), \
                patch.object(runner, 'install_grader'), \
                patch.object(runner, 'preflight', side_effect=ValueError('test')), \
                patch.object(runner, 'pause_transfer') as pause:
            with self.assertRaisesRegex(ValueError, 'test'):
                runner.worker()
            pause.assert_not_called()

    def test_refit_and_resume(self):
        with TemporaryDirectory() as tmp, patch.object(runner, 'OUT', Path(tmp)/'new'), \
                patch.object(six, 'BUNDLE', Path(tmp)/'inputs.zip'), \
                patch.object(six, 'WAV_HASHES', {}), patch.object(runner, 'PLANS', {}), \
                patch.object(runner, 'release_file'):
            tasks = {}
            with ZipFile(six.BUNDLE, 'w') as z:
                for s in ['neutral', 'angry']:
                    z.writestr(s+'.wav', s)
                    six.WAV_HASHES[s] = sha256(s.encode()).hexdigest()
                for task in [runner.BBH, runner.MATH]:
                    plan = dict(arms=extra.ARMS, collection_ids=['fit'], test_ids=['test'],
                                bank={'fit':dict(question='fit prompt'), 'test':dict(question='test prompt',answer='3')},
                                instruction='old ####', source='url', sha256='hash', grader='legacy')
                    runner.PLANS[task] = sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
                    tasks[task] = dict(plan=plan, vectors={'angry':'do not reuse'})
                z.writestr('reason.json', json.dumps(dict(tasks=tasks)))
            runs = runner.prepare()
            self.assertEqual([r.task for r in runs], ['bbh_multistep','math500'])
            self.assertIn('The answer is <number>.', runs[0].plan['instruction'])
            self.assertIn(r'\boxed{<answer>}', runs[1].plan['instruction'])
            for run in runs:
                key = 'math_verify' if run.task == runner.MATH else 'strict-match'
                model = MagicMock()
                model.generate.return_value = dict(response='  untouched\ntext  ')
                event = dict(step=1, positions=[0], delta=torch.ones(4096))
                with patch.object(extra.divergence.pilot,'measure',return_value=event) as fit, \
                        patch.object(runner,'grade_batch',return_value=[{key:True}]) as grade:
                    for _ in range(2):
                        for arm in runner.ARMS:
                            run.generate(model,None,arm)
                            self.assertTrue(runner.finished(run.task,arm))
                    prefix = runner.PROMPTS[run.task]
                    self.assertNotIn('hope', prefix)
                    self.assertNotIn('####', prefix)
                    fit.assert_called_once_with(model,None,run.paths,prefix+'\n\nfit prompt','angry')
                    self.assertEqual([x.args[0].name for x in model.generate.call_args_list],
                                     ['neutral.wav','angry.wav','neutral.wav'])
                    self.assertEqual(model.generate.call_args.args[1], prefix+'\n\ntest prompt')
                    self.assertEqual(model.steer.call_args.args[0::2],(31,1.0))
                    grade.assert_called_with(run.task,['test'],['  untouched\ntext  '])
            runner.PLANS[runner.MATH]='wrong'
            with self.assertRaisesRegex(ValueError, 'Unexpected original'):
                runner.prepare()
