import gzip
from contextlib import redirect_stdout
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import unittest
import wave
from unittest.mock import Mock, patch

import torch

import phi4_spoken_if as run
from bbh_candidate_adapters import phi_prompt


class PhiSpokenTests(unittest.TestCase):
    def test_native_and_aligned_templates(self):
        self.assertEqual(phi_prompt(run.INSTRUCTION), run.NATIVE)
        processor = Mock()
        wrapped = run.AlignedProcessor(processor)
        wrapped(text=run.NATIVE, audios=['original'])
        processor.assert_called_once_with(
            text='<|user|>This is the audio: <|audio_1|>. Follow the instructions in the audio.<|end|><|assistant|>',
            audios=['original'])
        with self.assertRaises(ValueError):
            wrapped(text='other')
        with patch.object(run, 'DIFFA_WORDING', True):
            self.assertIn('--diffa-wording', run.command('py', 'worker', 'ifeval'))

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        p = patch.multiple(run, OUT=self.root/'out', RUNS=self.root/'inputs', MANIFEST=self.root/'manifest.gz')
        p.start()
        self.addCleanup(p.stop)

    def test_canonical_partitions_and_manifest(self):
        # Also check the real MathIF repeated-question partition and both PBIF orders.
        original = run.ROOT / 'data/kimi-spoken-if-source.json.gz'
        run.MANIFEST.write_bytes(original.read_bytes())
        with gzip.open(original, 'rt') as stream:
            refs = json.load(stream)
        for task, size in run.SIZES.items():
            src = run.RUNS / task
            ref = refs[task]
            records = [dict(question_id=q, order=o, style=s, clip=f'{q}-{o}-{s}', prompt=run.INSTRUCTION)
                       for q,o,s,h,_ in ref['clips'] if s in run.NATURAL]
            requests = {r['clip']: dict(style=r['style']) for r in records}
            plan = dict(benchmark=task, placement='spoken', voice='en-US-JennyNeural',
                        bank=ref['bank'], records=records, requests=requests)
            run.write_json(src/'plan.json', plan)
            spec, mapping, _ = run.prepare(task)
            self.assertEqual(len(mapping), size * (4 if task=='pbif' else 2))
            self.assertFalse(set(spec['fit']) & set(spec['test']))
            self.assertEqual(len(spec['test']), size//2)
            self.assertEqual(spec['budget'], 1024)
            plan['records'][0]['prompt'] = 'wrong'
            run.write_json(src/'plan.json', plan)
            with self.assertRaisesRegex(ValueError, 'Invalid input'):
                run.prepare(task)

    def test_flipped_prompts_carriers_splits_and_summary(self):
        run.MANIFEST.write_bytes((run.ROOT/'data/kimi-spoken-if-source.json.gz').read_bytes())
        wavs = {}
        for i, style in enumerate(run.NATURAL):
            buf = io.BytesIO()
            with wave.open(buf, 'wb') as f:
                f.setparams((1, 2, 24000, 0, 'NONE', ''))
                f.writeframes(bytes([i,0])*20)
            wavs[style] = buf.getvalue()
        hashes = {s:sha256(data).hexdigest() for s,data in wavs.items()}
        with (patch.object(run, 'FLIPPED', True),
              patch.object(run.flipped_budget, 'WAV_HASHES', hashes),
              patch.object(run.flipped_budget, 'carrier', side_effect=lambda style,paths:wavs[style])):
            for task, size in dict(ifeval=541, mathif=420, ifbench=300, pbif=198).items():
                spec, records, receipt = run.prepare(task)
                self.assertEqual((len(spec['fit']),len(spec['test'])), (size//2,size-size//2))
                self.assertEqual(len(records), 2*size*len(spec['orders']))
                self.assertEqual(len(spec['hashes']), 2)
                self.assertEqual(spec['carrier'], 'Complete the task provided in the text.')
                plan = run.read(run.OUT/task/'plan.json')
                for order in spec['orders']:
                    q = spec['test'][0]
                    for style in run.NATURAL:
                        r = run.audio(task,spec,records[q,order,style])
                        self.assertEqual(r['prompt'],run.TASKS[task].prompts(plan['bank'][q])[order])
                        self.assertNotEqual(r['prompt'],run.INSTRUCTION)
                        self.assertEqual(r['audio_sha256'], hashes[style])
                self.assertEqual(run.prepare(task)[2],receipt)
            with redirect_stdout(io.StringIO()) as buf:
                run.summary('ifeval')
            self.assertIn('neutral 0/541, angry 0/541, L11 0/271, L0+L11 0/271',buf.getvalue())
            next((run.OUT/'ifeval/audio').glob('*.wav')).write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'Audio differs'):
                run.check('ifeval')

    def test_flipped_waits_for_spoken_and_propagates_mode(self):
        with (patch.multiple(run, FLIPPED=True, SPOKEN_OUT=self.root/'spoken', FOLLOWUP=self.root/'follow',
                             HANDOFF=self.root/'shared'), patch.object(run, 'lock') as acquire,
              patch.object(run, 'stop_exact') as stop, patch.object(run, 'check') as check,
              patch.object(run, 'run_pending') as launch):
            for stage in ('worker', 'generate', 'score'):
                self.assertIn('--flipped',run.command('python',stage,'ifeval'))
            run.worker(['ifeval'],False,{})
            self.assertEqual(acquire.call_args_list[0].args, (run.SPOKEN_OUT/'worker.lock',))
            self.assertEqual(acquire.call_args_list[0].kwargs, {'wait':True})
            stop.assert_not_called()
            check.assert_called_once_with('ifeval')
            launch.assert_called_once_with(['ifeval'],{})

    @unittest.skipUnless(sys.platform == 'linux', 'Linux /proc')
    def test_only_stop_the_exact_1k_worker(self):
        script = self.root / 'dummy.py'
        script.write_text('import time\nprint("ready")\ntime.sleep(60)\n')
        children = []
        try:
            for budget in ('1024', '2048'):
                child = subprocess.Popen([sys.executable, '-u', str(script), 'generate', 'mathif',
                                          '--budget', budget], cwd=self.root, stdout=subprocess.PIPE)
                children.append(child)
                self.assertEqual(child.stdout.readline(), b'ready\n')
            with patch.object(run, 'ROOT', self.root):
                run.stop_exact(sys.executable, script.name, 'generate', 'mathif', '--budget', '1024')
            self.assertEqual(children[0].wait(timeout=2), -signal.SIGTERM)
            self.assertIsNone(children[1].poll())
        finally:
            for child in children:
                child.terminate()
                child.wait()
                child.stdout.close()

    def test_handoff_preflights_before_stopping_followup_then_1k(self):
        with (patch.multiple(run, ROOT=Path('/workspace/repo'), SCORER=Path(sys.executable),
                             FOLLOWUP=self.root/'follow', HANDOFF=self.root/'shared'),
              patch.object(run, 'preflight', side_effect=ValueError('bad audio')) as check,
              patch.object(run, 'stop_exact') as stop, patch.object(run, 'run_pending') as launch):
            with self.assertRaisesRegex(ValueError, 'bad audio'):
                run.worker(['mathif'], True, run.space.KIMI)
            stop.assert_not_called()
            launch.assert_not_called()
            check.side_effect = None
            run.worker(['mathif'], True, run.space.KIMI)
            calls = [c.args for c in stop.call_args_list]
            self.assertEqual([c[2] for c in calls[:2]], ['worker', 'generate'])
            self.assertTrue(all(c[1]=='kimi_ifeval_l02_l12.py' for c in calls[:2]))
            self.assertTrue(all(c[1]=='kimi_spoken_l12.py' and c[-1]=='1024' for c in calls[2:]))
            launch.assert_called_once_with(['mathif'], run.space.KIMI)

    def test_cache_estimate_only_counts_pinned_private_blobs_once(self):
        folder = self.root / 'models--Qwen--Qwen2.5-Omni-7B'
        snap = folder / 'snapshots' / run.qwen.REVISION
        snap.mkdir(parents=True)
        blob = folder / 'blobs' / ('a'*64)
        blob.parent.mkdir()
        blob.write_bytes(b'x'*65536)
        (snap/'model.safetensors').symlink_to(blob)
        (snap/'duplicate.bin').symlink_to(blob)
        (snap/'missing.bin').symlink_to(folder/'blobs'/'missing')
        (snap/'real.bin').write_bytes(b'x'*65536)
        size = blob.stat().st_blocks * 512
        with (patch.object(run.space, 'HUB', self.root),
              patch.object(run, 'space_needed', return_value=size),
              patch.object(run.shutil, 'disk_usage', return_value=Mock(free=0)),
              patch.object(run.space, 'reclaim_weights') as evict):
            with self.assertRaisesRegex(RuntimeError, 'Kimi left untouched'):
                run.disk_check(run.release_candidates(True, False))
            selected = run.release_candidates(True, True)
            run.disk_check(selected)
            self.assertEqual(run.reclaimable('Qwen--Qwen2.5-Omni-7B',run.qwen.REVISION), size)
            os.link(blob, self.root/'shared')
            with self.assertRaises(RuntimeError):
                run.disk_check(selected)
            evict.assert_not_called()

    def test_no_background_start_when_space_is_short(self):
        with (patch.multiple(run, ROOT=Path('/workspace/repo'), SCORER=Path(sys.executable)),
              patch.object(run, 'disk_check', side_effect=RuntimeError('Short by 1 GiB')) as check,
              patch.object(run.subprocess, 'Popen') as launch):
            with self.assertRaisesRegex(RuntimeError, 'Short by'):
                run.start(['mathif'], True, True, True)
            check.assert_called_once_with(run.release_candidates(True, True))
            launch.assert_not_called()

    def test_release_only_when_needed_and_opted_in(self):
        with (patch.dict(os.environ), patch.object(run, 'space_needed', return_value=100),
              patch.object(run.shutil, 'disk_usage', return_value=Mock(free=10)) as disk,
              patch.object(run, 'gpu') as gpu, patch.object(run.space, 'reclaim_weights') as release,
              patch.object(run.subprocess, 'run', return_value=Mock(returncode=0))):
            with self.assertRaisesRegex(RuntimeError, 'Free space'):
                run.run_pending([], {})
            release.assert_not_called()
            disk.return_value.free = 200
            run.run_pending([], run.space.KIMI)
            release.assert_not_called()
            disk.return_value.free = 10
            release.side_effect = lambda *a, **kw: setattr(disk.return_value, 'free', 200)
            run.run_pending([], run.release_candidates(True, True))
            gpu.assert_called_once()
            repo, rev = next(iter(run.space.KIMI.items()))
            release.assert_called_once_with(repo.replace('--','/',1),100,revision=rev)
            release.reset_mock()
            release.side_effect = None
            disk.return_value.free = 10
            with self.assertRaisesRegex(RuntimeError, 'Free space'):
                run.run_pending([], run.release_candidates(True, True))
            self.assertEqual(release.call_count, len(run.space.KIMI)+1)
            release.assert_called_with(run.qwen.MODEL,100,revision=run.qwen.REVISION)

    def test_native_capture_edits_resume_and_paired_summary(self):
        task = 'ifbench'
        out = run.OUT/task
        spec = dict(fit=['a'], test=['b'], orders=[''], strength=-1)
        run.write_json(out/'protocol.json', spec)
        receipt = run.digest(out/'protocol.json')
        run.write_json(run.RUNS/task/'plan.json', dict(bank={}))
        records = {(q,'',s):dict(question_id=q, style=s, order='') for q in ('a','b') for s in run.NATURAL}
        calls = []

        def generate(record, **kw):
            calls.append((record,kw))
            angry = record['style']=='angry'
            if kw.get('collect'):
                self.assertEqual(record['question_id'], 'a')
                self.assertEqual(kw['capture_layers'], [0,11])
                means = torch.zeros(2,2,3072)
                if angry:
                    means[0,1] += 4
                    means[1,0] += 7
                return dict(means=means, response='fail', response_tokens=1)
            self.assertEqual(record['question_id'], 'b')
            edits = kw['interventions'] or []
            if edits:
                self.assertFalse(angry)
            return dict(response='pass' if len(edits) == 2 else 'fail', response_tokens=1)

        def score(cache, bank, rows):
            return [dict(strict_prompt=r['response']=='pass', loose_prompt=True) for r in rows]

        with (patch.object(run, 'prepare', return_value=(spec,records,receipt)),
              patch.object(run, 'audio', side_effect=lambda task,spec,r:r),
              patch.object(run.ifbench, 'score', side_effect=score)):
            run.generate_task(task, generate)
            run.generate_task(task, generate)
            self.assertEqual(len(calls),6)
            self.assertEqual([[(e['layer'], e['group'], e['strength'], e['direction'][0].item())
                               for e in kw['interventions']] for _,kw in calls[-2:]],
                             [[(11,'answer',-1,7)],[(0,'audio',-1,4),(11,'answer',-1,7)]])
            path = next((out/'answers/L0+L11').glob('*.json'))
            path.rename(self.root/'paused')
            partial = run.score(task,live=True)
            self.assertEqual(partial['natural strict_prompt angry vs neutral']['n'],2)
            self.assertFalse(any(k.startswith('test') for k in partial))
            self.assertFalse(run.complete(task))
            with self.assertRaisesRegex(ValueError,'Missing answer'):
                run.score(task)
            run.generate_task(task, generate)
            self.assertEqual(len(calls),7)
            results = run.score(task)
            self.assertEqual(results['test strict_prompt L0+L11 vs L11']['wins'],1)
            self.assertTrue(run.complete(task))
            run.write_json(path, dict(protocol='invalid'))
            with self.assertRaisesRegex(ValueError, 'Incompatible answer'):
                run.generate_task(task, generate)
