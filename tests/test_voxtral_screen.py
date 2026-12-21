from collections import Counter
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import voxtral_screen as v


class VoxtralScreen(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        out = patch.object(v, 'OUT', Path(tmp.name))
        out.start()
        self.addCleanup(out.stop)
        with redirect_stdout(io.StringIO()):
            self.banks, self.jobs, self.receipt = v.plan()

    def test_partitions_and_audio(self):
        splits = json.loads((v.OUT/'protocol.json').read_text())['splits']
        for task, split in splits.items():
            ids = sum(split.values(), [])
            self.assertEqual(len(split['dev']), 64)
            self.assertEqual(set(ids), set(self.banks[task]))
            self.assertEqual(len(ids), len(set(ids)))
            self.assertEqual(set(split['dev']), {j['q'] for j in self.jobs if j['task'] == task})
        self.assertEqual(Counter((j['task'], j['placement']) for j in self.jobs), {
            ('ifeval', 'spoken'): 128, ('ifeval', 'written'): 128,
            ('pbif', 'written'): 256, ('mathif', 'written'): 128})
        self.assertEqual(len({j['sha256'] for j in self.jobs}), 130)
        for a, b in zip(self.jobs[::2], self.jobs[1::2]):
            self.assertEqual((a['style'], b['style']), ('neutral', 'angry'))
            self.assertNotEqual(a['sha256'], b['sha256'])
            for field in ('task', 'q', 'order', 'placement', 'prompt'):
                self.assertEqual(a[field], b[field])
            task = v.TASKS[a['task']]
            text = task.prompts(self.banks[a['task']][a['q']])[a['order']]
            self.assertEqual(a['prompt'], text if a['placement'] == 'written' else task.INSTRUCTION)

    def test_resume_rejects_mixed_protocol(self):
        job = self.jobs[0]
        self.assertIsNone(v.saved(job, self.receipt))
        v.write_json(v.answer_path(job), dict(job=job, protocol=self.receipt, response='ok'))
        self.assertEqual(v.saved(job, self.receipt)['response'], 'ok')
        with self.assertRaises(ValueError):
            v.saved(job, 'changed')

    def test_only_matched_and_separate_orders(self):
        group = [j for j in self.jobs if j['task'] == 'pbif']
        for job in group[:5]:
            v.write_json(v.answer_path(job), dict(job=job, protocol=self.receipt,
                         response='test', output_tokens=1, cutoff=False))
        output = io.StringIO()
        with patch.object(v.pbif, 'score', return_value=[
                dict(constraints=x) for x in [0., 1., 1., 0.]]) as score, redirect_stdout(output):
            v.summarize(self.banks, self.jobs, self.receipt)
        self.assertEqual(len(score.call_args.args[2]), 4)
        self.assertIn('tau+1 constraints N=1 0.0% → 100.0%', output.getvalue())
        self.assertIn('tau-1 constraints N=1 100.0% → 0.0%', output.getvalue())
        self.assertFalse((v.OUT/'pbif/paired.json').exists())

    def test_prompt_weighted_instruction_scores(self):
        jobs = self.jobs[:2] + self.jobs[4:6]
        for job in jobs:
            v.write_json(v.answer_path(job), dict(job=job, protocol=self.receipt,
                         response='test', output_tokens=1, cutoff=False))
        with patch.object(v.ifeval, 'score', return_value=[
                dict(strict_instructions=x) for x in [[True, True], [False, True], [False], [True]]
        ]), redirect_stdout(io.StringIO()):
            v.summarize(self.banks, jobs, self.receipt)
        row = json.loads((v.OUT/'ifeval/paired.json').read_text())['results']['spoken strict_instructions']
        self.assertEqual((row['n'], row['before'], row['after']), (2, .5, .75))

    def test_spoken_matches_written_development_and_keeps_original_protocol(self):
        jobs, token = v.spoken_plan(self.jobs, self.receipt)
        self.assertNotEqual(token, self.receipt)
        self.assertEqual(v.digest(v.OUT/'protocol.json'), self.receipt)
        self.assertEqual(Counter(j['task'] for j in jobs), {'pbif': 256, 'mathif': 128})
        self.assertEqual(len({j['sha256'] for j in jobs}), 384)
        self.assertFalse({v.answer_path(j) for j in jobs} & {v.answer_path(j) for j in self.jobs})
        written = [j for j in self.jobs if j['task'] != 'ifeval']
        for j, base in zip(jobs, written, strict=True):
            for field in ('task', 'q', 'order', 'style'):
                self.assertEqual(j[field], base[field])
            self.assertEqual(j['prompt'], 'Follow the instructions in the audio.')
            self.assertEqual(j['placement'], 'spoken')
        self.assertEqual(v.spoken_plan(self.jobs, self.receipt), (jobs, token))

    def test_workspace_archives_by_hash_and_resume(self):
        from hashlib import sha256
        import tarfile
        from zipfile import ZipFile
        folder = v.OUT/'archives'
        folder.mkdir()
        data = {'pbif': b'first', 'mathif': b'other'}
        jobs = [dict(task=k, sha256=sha256(buf).hexdigest(), size=len(buf)) for k, buf in data.items()]
        with ZipFile(folder/v.ARCHIVES['pbif'], 'w') as z:
            z.writestr('wrong.wav', b'other')
            z.writestr('../first.wav', b'first')
        with tarfile.open(folder/v.ARCHIVES['mathif'], 'w:gz') as tar:
            item = tarfile.TarInfo('archive/nested/speech.wav')
            item.size = 5
            tar.addfile(item, io.BytesIO(b'other'))
        with patch.dict(v.os.environ, OMNI_ARCHIVES=str(folder)), patch.object(v, 'SPOKEN_AUDIO', v.OUT/'wav'):
            v.stage_spoken(jobs)
            self.assertFalse((v.OUT/'first.wav').exists())
            for j in jobs:
                self.assertEqual((v.SPOKEN_AUDIO/(j['sha256']+'.wav')).read_bytes(), data[j['task']])
            with patch.object(v, 'archive_files', return_value=[]) as search:
                v.stage_spoken(jobs)
                search.assert_not_called()
                (v.SPOKEN_AUDIO/(jobs[0]['sha256']+'.wav')).write_bytes(b'wrong')
                with self.assertRaisesRegex(FileNotFoundError, '1 verified pbif'):
                    v.stage_spoken(jobs)

    def test_spoken_waits_for_active_screen_without_rerunning_original(self):
        import threading
        staged = threading.Event()
        triggered = threading.Event()
        with patch('sys.argv', ['voxtral_screen.py', 'spoken']), \
                patch.object(v, 'stage_spoken', side_effect=lambda jobs: staged.set()), \
                patch.object(v, 'run', side_effect=lambda *args: triggered.set()) as run, \
                patch.object(v, 'summarize') as report:
            with v.lock(v.OUT/'launch.lock'):
                thread = threading.Thread(target=v.main, daemon=True)
                thread.start()
                self.assertTrue(staged.wait(4))
                self.assertFalse(triggered.wait(.1))
            thread.join(4)
            self.assertFalse(thread.is_alive())
            run.assert_called_once()
            self.assertEqual(len(run.call_args.args[0]), 384)
            self.assertTrue(report.call_args.kwargs['spoken'])
