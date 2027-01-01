from contextlib import ExitStack, nullcontext, redirect_stdout
import io
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from v2 import kimi_l26 as job
from v2.utils import digest, lock, write_json


class KimiLayer26(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        enter = self.stack.enter_context
        self.base = Path(enter(TemporaryDirectory()))
        enter(redirect_stdout(io.StringIO()))
        enter(patch.multiple(job, OUT=self.base/'new', ARCHIVE=self.base/'new.tar.gz'))
        enter(patch.object(job.full, 'OUT', self.base/'original'))
        enter(patch.object(job.full.prior, 'OUT', self.base/'254'))
        enter(patch.object(job.old, 'OUT', self.base/'others'))
        self.model = Mock(settings={}, layers=[torch.nn.Linear(1, 1)]*28)

    def test_full_refit_uses_layer26_and_separate_neutral_copy(self):
        fit = [str(i) for i in range(270)]
        spec = dict(fit=fit, test=['test'], refit254='old', layer=22, strength=1)
        inputs = {(q,'','neutral'):dict(record=dict(question_id=q, style='neutral', order=''))
                  for q in fit[:254]}
        source = job.full.answer_path('neutral','test')
        write_json(source, dict(question_id='test', response='baseline',
                                settings=job.full.stamp('neutral','source')))
        original = digest(source)
        state = dict(style='angry',protocol='old',count=200,
                     ids=[job.full.row_id(x['record']) for x in inputs.values()])
        total = torch.ones(28,3584,dtype=torch.float64)
        total[26] *= 400
        path = job.full.prior.OUT/'ifeval/angry'
        job.full.save_tensor(path/'partial.pt',dict(state,total=total))
        job.full.save_tensor(path/'vectors.pt',dict(state,vectors=(total/200).float()))
        with patch.dict(job.SOURCE, ifeval='source'), patch.object(job,'STYLES',('angry',)):
            cohort=job.check_source('ifeval',(spec,inputs,'source'))
        self.assertEqual(cohort[0]['layer'],26)
        self.assertEqual(spec['layer'],22)
        delta=torch.ones(28,3584)
        delta[26]*=3
        self.model.generate.return_value = {'response':'steered'}
        with patch.object(job.full,'clip',return_value=('wav','instruction')), \
             patch.object(job.old.sweep,'collect',side_effect=[({},None)]+[({},delta)]*15) as collect, \
             patch.object(job.old.sweep,'intervention',return_value=nullcontext()) as steer:
            job.generate_ifeval(self.model,None,'angry',cohort)
            job.generate_ifeval(self.model,None,'angry',cohort)
            self.assertEqual(collect.call_count,16)
            self.assertEqual(steer.call_count,1)
            self.assertEqual(steer.call_args.args[1],('all',26,1))
            torch.testing.assert_close(steer.call_args.args[2], torch.full((3584,),445/215))
        self.assertEqual(original,digest(source))
        self.assertFalse((job.full.OUT/'angry').exists())
        root=job.folder('ifeval')
        self.assertEqual(job.read(root/'neutral/answers/test.json')['response'],'baseline')
        self.assertEqual(job.read(root/'neutral/answers/test.json')['source_protocol'],'source')
        write_json(root/'angry/answers/test.json',dict(question_id='test',settings={},response='stale'))
        with self.assertRaisesRegex(ValueError,'Stale answer'):
            job.generate_ifeval(self.model,None,'angry',cohort)

    def test_reject_wrong_split_and_missing_fit(self):
        with self.assertRaisesRegex(ValueError, 'protocol'):
            job.check_source('mathif',({}, {}, 'other'))
        with self.assertRaisesRegex(ValueError, 'split'):
            job.check_source('pbif',(dict(fit=['q'],test=['q']),{},job.SOURCE['pbif']))
        with self.assertRaises(FileNotFoundError):
            job.check_source('mathif',(dict(fit=['a'],test=['b']),{},job.SOURCE['mathif']))

    def test_preemption_rejects_other_processes_and_missing_pid(self):
        with patch.object(os,'kill') as kill, patch.object(job.signal,'pidfd_send_signal',create=True) as send:
            self.assertFalse(job.handoff(None))
            self.assertFalse(job.handoff(100000000))
            with self.assertRaisesRegex(ValueError,'written MathIF'):
                job.handoff(os.getpid())
            kill.assert_not_called()
            send.assert_not_called()

    def test_requeue_under_lease_then_all_twelve_arms(self):
        lease=self.base/'lease'
        cohorts={task: (dict(model={}),{},'token') for task in job.SOURCE}
        def restart():
            with self.assertRaises(BlockingIOError), lock(lease):
                self.fail('lease was free')
        with patch.dict(sys.modules,{'kimia_infer.utils.sampler':SimpleNamespace(KimiASampler=None)}), \
             patch.object(job,'prepare',return_value=cohorts),patch.object(job,'handoff',return_value=True), \
             patch.object(job.full.extra,'LEASE',lease),patch.object(job,'gpu',return_value=nullcontext()), \
             patch.multiple(job.written, OUT=self.base/'written', ARCHIVE=self.base/'missing'), \
             patch.object(job.written,'start',side_effect=restart) as start, \
             patch.object(job.old.sweep.fit,'Kimi',return_value=self.model), \
             patch.object(job,'generate_ifeval') as generate,patch.object(job.old,'generate_arm') as arm, \
             patch.object(job.subprocess,'run') as score,patch.object(job,'export') as export:
            job.run(123)
        start.assert_called_once()
        self.assertEqual(generate.call_count,4)
        self.assertEqual(arm.call_count,8)
        for call in arm.call_args_list:
            self.assertEqual(call.args[4:6],(26,1))
            self.assertTrue(call.kwargs['reuse'])
        self.assertEqual(score.call_count,12)
        export.assert_called_once()

    def test_repeat_launch_and_incomplete_export(self):
        with lock(job.OUT/'worker.lock'),patch.object(job.subprocess,'Popen') as launch:
            job.start(None)
            launch.assert_not_called()
        with self.assertRaises(ValueError):
            job.export()
        self.assertFalse(job.ARCHIVE.exists())
