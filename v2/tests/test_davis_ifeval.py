from contextlib import ExitStack, nullcontext, redirect_stdout
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import random
import tarfile
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from v2 import davis_ifeval as job
from v2.utils import lock


class DavisPilot(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        enter = stack.enter_context
        base = Path(enter(TemporaryDirectory()))
        enter(redirect_stdout(io.StringIO()))
        bank = {str(i): {"prompt": str(i)} for i in range(541)}
        self.ids = random.Random(42).sample(sorted(bank), 100)
        signature = json.dumps([(q, q) for q in self.ids]).encode()
        hashes = {s: sha256(s.encode()).hexdigest() for s in job.WAV}
        enter(patch.multiple(job, ROOT=base, MIX=base/'mix', OUT=base/'pilot',
                             ARCHIVE=base/'results.tar.gz', PREVIEW=base/'preview',
                             WAV=hashes, PROMPTS=sha256(signature).hexdigest()))
        job.PREVIEW.mkdir()
        for s in hashes:
            (job.PREVIEW / f'Davis-{s}.wav').write_bytes(s.encode())
        self.bank = bank
        enter(patch.object(job.ifeval, 'examples', return_value=bank))
        enter(patch.object(job.l26, 'OUT', base/'l26'))
        enter(patch.object(job.l26.written, 'OUT', base/'mathif'))
        self.lease = base/'queue.lock'
        enter(patch.object(job.l26.full.extra, 'LEASE', self.lease))
        self.args = SimpleNamespace(pause_l26=100, waiting_written=200)

    def test_same_questions_and_verified_audio_on_resume(self):
        plan = job.prepare()
        self.assertEqual(plan, job.prepare())
        self.assertEqual(plan['budget'], 1024)
        self.assertEqual(plan['placement'], 'flipped')
        for style in job.WAV:
            records = [r for r in plan['records'] if r['style'] == style]
            self.assertEqual([r['question_id'] for r in records], self.ids)
            self.assertTrue(all(r['clip'] == style for r in records))
        (job.OUT/'audio/sad.wav').write_bytes(b'other')
        with self.assertRaisesRegex(ValueError, 'Changed saved audio'):
            job.prepare()

    def test_changed_question_or_preview_fails(self):
        q = self.ids[0]
        self.bank[q]['prompt'] = 'changed'
        with self.assertRaisesRegex(ValueError, 'questions'):
            job.prepare()
        self.bank[q]['prompt'] = q
        (job.PREVIEW/'Davis-angry.wav').write_bytes(b'other')
        with self.assertRaisesRegex(ValueError, 'Different Davis'):
            job.prepare()

    def test_generate_score_resume_export(self):
        model = Mock(settings=job.MODEL)
        model.generate.side_effect = lambda path, prompt: dict(response=path.stem)
        def score(cache, bank, rows):
            return [dict(strict_prompt=r['response']=='angry',
                         strict_instructions=[True, r['response']=='angry']) for r in rows]
        with patch.object(job.experiment, 'gpu', return_value=nullcontext()), \
             patch.object(job.experiment, 'backend', return_value=model), \
             patch.object(job.ifeval, 'score', side_effect=score):
            job.run()
            job.run()
        self.assertEqual(model.generate.call_count, 500)
        with tarfile.open(job.ARCHIVE) as archive:
            self.assertEqual(len(archive.extractfile('natural/scores.jsonl').readlines()), 500)
            rows = json.load(archive.extractfile('natural/summary.json'))
            angry = {r['metric']: r['vs_neutral'] for r in rows if r['style']=='angry'}
            self.assertEqual(angry['strict_prompt']['wins'], 100)
            self.assertEqual(angry['strict_instructions']['instructions'], 200)
            self.assertEqual(angry['strict_instructions']['gain_pp'], 50)

    def test_preflight_failure_does_not_interrupt_kimi(self):
        with patch.object(job, 'environment', return_value={}), \
             patch.object(job.subprocess, 'run', side_effect=RuntimeError('cache')), \
             patch.object(job, 'priority') as priority:
            with self.assertRaisesRegex(RuntimeError, 'cache'):
                job.worker(self.args)
            priority.assert_not_called()

    def test_reject_wrong_process_and_duplicate_start(self):
        with patch.object(job.l26,'handoff') as handoff, patch.object(job.os,'kill') as kill:
            with self.assertRaisesRegex(ValueError, 'L26 worker'):
                job.priority(os.getpid(), 200, self.fail)
            handoff.assert_not_called()
            kill.assert_not_called()
        with lock(job.OUT/'worker.lock'), patch.object(job.subprocess, 'Popen') as launch:
            job.start(self.args)
            launch.assert_not_called()

    def test_preempt_then_restore_both_jobs_even_on_failure(self):
        def execute():
            with self.assertRaises(BlockingIOError), lock(self.lease):
                self.fail('queue lease was free')
            raise RuntimeError('pilot failed')
        with patch.object(job, 'verified_l26', return_value=True), \
             patch.object(job.l26, 'handoff', return_value=True) as handoff, \
             patch.object(job.os, 'kill') as kill, patch.object(job.l26,'start') as restore:
            with self.assertRaisesRegex(RuntimeError,'pilot failed'):
                job.priority(100, 200, execute)
            handoff.assert_called_once_with(200)
            kill.assert_called_once_with(100, job.signal.SIGTERM)
            restore.assert_called_once_with(None, resume_written=True)
        with lock(self.lease):
            pass

    def test_partial_model_cache_rejected(self):
        with patch.object(job, 'HUB', job.ROOT/'hub'):
            for name, rev in job.MODEL['checkpoint'].items():
                folder = job.HUB / ('models--' + name.replace('/', '--')) / 'snapshots' / rev
                folder.mkdir(parents=True)
                (folder/'config.json').write_text('{}')
                (folder/'pytorch_model.bin').write_bytes(b'test')
            job.check_weights(job.MODEL['checkpoint'])
            (folder/'model.safetensors.index.json').write_text('{"weight_map":{"w":"missing"}}')
            with self.assertRaisesRegex(ValueError, 'Missing weights'):
                job.check_weights(job.MODEL['checkpoint'])

    def test_resume_flag_enqueues_mathif_while_l26_holds_lease(self):
        with patch.object(job.l26, 'prepare', return_value={}), \
             patch.object(job.l26.written, 'ARCHIVE', job.ROOT/'missing'), \
             patch.object(job.l26.written, 'start') as start, \
             patch.object(job.l26, 'gpu', side_effect=RuntimeError('stop before loading')):
            def check_lock():
                with self.assertRaises(BlockingIOError), lock(self.lease):
                    self.fail('free lease')
            start.side_effect = check_lock
            with self.assertRaisesRegex(RuntimeError, 'stop before loading'):
                job.l26.run(None, resume_written=True)
            start.assert_called_once()
