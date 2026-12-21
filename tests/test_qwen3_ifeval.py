import io
import tempfile
import unittest
from contextlib import redirect_stdout
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import qwen3_ifeval as q
from qwen3_ifeval import o


class Qwen3Queue(unittest.TestCase):
    def test_paired_plan(self):
        bank, hashes, ids = o.plan()
        jobs = list(o.jobs(bank, ids, q.PLACES))
        self.assertEqual(len(jobs), 4064)
        self.assertEqual(len(hashes), 2036)
        self.assertEqual(o.STYLES, ('neutral', 'angry', 'happy', 'sad'))
        for spoken, written in zip(jobs[::2], jobs[1::2]):
            question, style = spoken[:2]
            self.assertEqual(spoken[2:], ('spoken', f'{question}/{style}.wav', o.ifeval.INSTRUCTION))
            self.assertEqual(written, (question, style, 'written', f'written/{style}.wav', bank[question]['prompt']))

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for mod, key, val in [(o, 'AUDIO', self.root/'audio'), (q, 'OUT', self.root/'out'),
                              (o, 'OUT', self.root/'out')]:
            override = patch.object(mod, key, val)
            override.start()
            self.addCleanup(override.stop)
        self.bank = {'q': {'prompt': 'test'}}
        clips = {j[3] for j in o.jobs(self.bank, ['q'])}
        self.hashes = {clip: sha256(clip.encode()).hexdigest() for clip in clips}
        for clip in clips:
            if not clip.startswith('written/'):
                o.atomic_bytes(o.AUDIO/clip, clip.encode())

    def write_zip(self):
        with ZipFile(self.root/'omni-written.zip', 'w') as archive:
            for style in o.STYLES:
                clip = f'written/{style}.wav'
                archive.writestr(clip, clip.encode())

    def test_late_upload_and_wrong_phrase(self):
        with ZipFile(self.root/'kimi-ifeval-flip-inputs.zip', 'w') as archive:
            for s in o.STYLES:
                archive.writestr(f'rate+0-{s}.wav', b'wrong phrase')
        self.assertFalse(q.stage_written(self.root, self.hashes))
        with patch.object(q, 'run') as run, patch.object(q.time, 'sleep', side_effect=lambda _: self.write_zip()), \
                redirect_stdout(io.StringIO()):
            q.queue(self.bank, self.hashes, ['q'], self.root, 'bf16')
        self.assertEqual([c.args[3] for c in run.call_args_list], [('spoken',), ('written',)])
        with self.assertRaisesRegex(ValueError, 'Saved settings'), redirect_stdout(io.StringIO()):
            q.queue(self.bank, self.hashes, ['q'], self.root, 'nf4')

    def test_both_and_skip_complete_without_model(self):
        self.write_zip()
        with patch.object(q, 'run') as run, redirect_stdout(io.StringIO()):
            q.queue(self.bank, self.hashes, ['q'], self.root, 'nf4')
            self.assertEqual(run.call_args.args[3], q.PLACES)
        for record, path, _ in o.records(self.bank, self.hashes, ['q']):
            o.write_json(path, dict(record=record, scores={}))
        with patch.object(q, 'checkpoint') as ckpt, redirect_stdout(io.StringIO()):
            q.queue(self.bank, self.hashes, ['q'], self.root, 'nf4')
            ckpt.assert_not_called()
        (o.AUDIO/'written/happy.wav').write_bytes(b'bad')
        with self.assertRaisesRegex(ValueError, 'changed recording'), redirect_stdout(io.StringIO()):
            q.queue(self.bank, self.hashes, ['q'], self.root, 'nf4')

    def test_single_emotion_reuses_natural_and_filters_both_placements(self):
        self.write_zip()
        with patch.object(q, 'run'), redirect_stdout(io.StringIO()):
            q.queue(self.bank, self.hashes, ['q'], self.root, 'bf16')
        original = o.digest(q.OUT/'protocol.json')
        self.assertEqual(q.selected_styles(), o.STYLES)
        scores = {m: dict(prompt=True, instructions=[True]) for m in ('strict', 'loose')}
        for rec, path, _ in o.records(self.bank, self.hashes, ['q']):
            if rec['style'] in ('neutral', 'angry'):
                o.write_json(path, dict(record=rec, scores=scores, response='ok', cutoff=False, output_tokens=1))
        (o.AUDIO/'written/happy.wav').unlink()
        (o.AUDIO/'q/sad.wav').unlink()
        styles = q.selected_styles('angry')
        with patch.object(q, 'checkpoint') as fetch, redirect_stdout(io.StringIO()):
            q.queue(self.bank, self.hashes, ['q'], self.root, 'bf16', styles=styles)
            fetch.assert_not_called()
        self.assertEqual(q.selected_styles(), ('neutral', 'angry'))
        self.assertEqual(q.selected_styles('all'), o.STYLES)
        self.assertEqual(o.digest(q.OUT/'protocol.json'), original)
        for place in q.PLACES:
            with patch.object(o, 'paired', return_value={'gain_pp': 0}), \
                    patch.object(o, 'paired_mean', return_value={'gain_pp': 0}), redirect_stdout(io.StringIO()) as log:
                o.summary(self.bank, self.hashes, ['q'], (place,), styles=q.selected_styles())
            self.assertIn('2/2 answers, 1/1 matched', log.getvalue())
            self.assertIn(f'{place.upper()} | neutral | angry', log.getvalue())
            self.assertNotIn('happy', log.getvalue())

    def test_all_three_choices_keep_neutral(self):
        bank, hashes, ids = o.plan()
        for emotion in ['angry', 'happy', 'sad']:
            jobs = list(o.jobs(bank, ids, q.PLACES, styles=q.selected_styles(emotion)))
            self.assertEqual(len(jobs), 2032)
            self.assertEqual({r[1] for r in jobs}, {'neutral', emotion})
        with self.assertRaises(ValueError):
            q.selected_styles('neutral')
