import io
import tempfile
import unittest
from contextlib import redirect_stdout
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import omni_ifeval as omni


class RestoredJenny(unittest.TestCase):
    def test_spoken_then_both(self):
        bank, hashes, ids = omni.plan()
        spoken = ('spoken',)
        self.assertEqual(omni.STYLES, ('neutral', 'angry', 'happy', 'sad'))
        self.assertEqual(len(list(omni.jobs(bank, ids, spoken))), 2032)
        with tempfile.TemporaryDirectory() as tmp, patch.object(omni, 'OUT', Path(tmp)):
            for rec, path, _ in omni.records(bank, hashes, ids[:4], spoken):
                self.assertEqual(rec['placement'], 'spoken')
                omni.write_json(path, dict(record=rec, scores={}))
            pending = [rec for rec, _, result in omni.records(bank, hashes, ids[:4])
                       if result is None]
            self.assertEqual(len(pending), 16)
            self.assertTrue(all(r['placement'] == 'written' for r in pending))
            output = io.StringIO()
            with redirect_stdout(output):
                omni.summary(bank, hashes, ids[:4])
            self.assertIn('16/32 answers, 0/4 matched', output.getvalue())

    def test_restored_layouts(self):
        bank = {'q': {'prompt': 'Test'}}
        clips = sorted({row[3] for row in omni.jobs(bank, ['q'])})
        hashes = {clip: sha256(clip.encode()).hexdigest() for clip in clips}
        for layout in ('jenny', 'jenny.zip', 'directory', 'nested'):
            with self.subTest(layout=layout), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                source = root / 'jenny'
                if layout in ('directory', 'nested'):
                    source.mkdir()
                if layout == 'directory':
                    for i, clip in enumerate(clips):
                        (source / f'{i}.wav').write_bytes(clip.encode())
                else:
                    path = source / 'inputs.zip' if layout == 'nested' else root / layout
                    with ZipFile(path, 'w') as z:
                        z.writestr('wrong.wav', b'not a matching clip')
                        for i, clip in enumerate(clips):
                            z.writestr(f'{i}.wav', clip.encode())
                with patch.object(omni, 'AUDIO', root / 'staged'), redirect_stdout(io.StringIO()):
                    omni.stage_audio(bank, hashes, ['q'], root)
                    omni.check_audio(bank, hashes, ['q'])
                    self.assertFalse((omni.AUDIO / 'wrong.wav').exists())
