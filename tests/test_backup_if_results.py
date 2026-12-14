import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import backup_if_results as b


class ResultsBackupTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.destination = Path(temp.name)
        self.root = self.destination / 'repo'
        (self.root / 'outputs').mkdir(parents=True)

    def put(self, path, content=b'{}'):
        file = self.root / path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(content)
        return file

    def test_keeps_live_answers_scored_rows_and_references(self):
        names = [
            'outputs/v2/diffa-flipped-1024-followup/ifeval/steered/run/answers/a.json',
            'outputs/v2/diffa-flipped-1024-followup/ifeval/steered/run/scores.jsonl',
            'outputs/v2/diffa-flipped-livebench-1024/2024-11-25/natural/summary.json',
            'outputs/kimi-spoken-ifeval-2k-angry-overnight/scores/L09.json',
            'outputs/kimi-spoken-2k-divergence-all-l09-x1/ifbench/answers/sad/a.json',
            'outputs/qwen-spoken/ifeval/paired.json',
            'outputs/phi4-spoken-native-1024/mathif/vectors.pt',
            'outputs/legacy/deliveries.jsonl',
            'data/diffa-flipped-1k/reference.json.gz',
        ]
        for name in names:
            self.put(name)
        for name in ['a.wav', 'weights.safetensors', 'pairs/q.pt', 'worker.lock',
                     'run.log', '.temp.json', 'credentials.json', 'access_token.json']:
            self.put('outputs/legacy/' + name)
        (self.root / 'outputs/legacy/link.json').symlink_to(self.root / names[0])
        (self.root / 'outputs/linked').symlink_to(self.root / 'outputs/legacy', target_is_directory=True)
        path, manifest = b.backup(self.root, self.destination, 'machine')
        self.assertEqual(set(manifest['sha256']), set(names))
        self.assertEqual(b.verify(path)['notes'], [])
        self.assertEqual(manifest['files_by_run']['outputs/v2/diffa-flipped-1024-followup'], 2)
        with zipfile.ZipFile(path) as z:
            for name in names:
                self.assertEqual(z.read(name), (self.root / name).read_bytes())

    def test_torn_tail_preserves_source_and_next_snapshot(self):
        name = 'outputs/task/results.jsonl'
        original = b'{"answer":"ok"}\n{"answer":'
        file = self.put(name, original)
        path, manifest = b.backup(self.root, self.destination, 'machine')
        self.assertEqual(file.read_bytes(), original)
        self.assertIn(name, manifest['notes'][0])
        file.write_bytes(original + b'1}')
        other, _ = b.backup(self.root, self.destination, 'machine')
        self.assertNotEqual(path, other)
        with zipfile.ZipFile(path) as first, zipfile.ZipFile(other) as second:
            self.assertEqual(first.read(name), b'{"answer":"ok"}\n')
            self.assertEqual(second.read(name), file.read_bytes())

    def test_low_space_and_missing_results_leave_no_archive(self):
        with self.assertRaisesRegex(RuntimeError, 'No results'):
            b.backup(self.root, self.destination, 'machine')
        file = self.put('outputs/test/paired.json')
        with patch.object(b.shutil, 'disk_usage') as usage:
            usage.return_value.free = b.RESERVE - 1
            with self.assertRaisesRegex(RuntimeError, '1 GiB'):
                b.backup(self.root, self.destination, 'machine')
        self.assertEqual(list(self.destination.iterdir()), [self.root])
        self.assertEqual(file.read_bytes(), b'{}')

    def test_changed_member_fails_verification(self):
        path = self.destination / 'changed.zip'
        with zipfile.ZipFile(path, 'w') as z:
            z.writestr('a.json', b'{"answer":"changed"}')
            z.writestr('snapshot.json', json.dumps({'sha256': {'a.json': hashlib.sha256(b'{}').hexdigest()}}))
        with self.assertRaisesRegex(ValueError, 'Checksum mismatch'):
            b.verify(path)
