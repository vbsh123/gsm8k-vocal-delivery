import fcntl
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest


class ReviewQueue(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        script = Path(__file__).resolve().parents[1]/'setup_qwen25_l20.sh'
        shutil.copy(script, self.root)
        self.py = self.root/'.venv-diffa/bin/python'
        self.py.parent.mkdir(parents=True)
        self.py.write_text('#!/bin/bash\necho "$*" >> calls\n')
        self.py.chmod(0o755)
        self.natural = self.root/'outputs/qwen25-spoken-1024-natural-terrified'
        self.natural.mkdir(parents=True)
        self.base = self.root/'outputs/qwen25-spoken-ifeval-1024-reverse-dev128'
        (self.base/'neutral/test').mkdir(parents=True)
        (self.base/'protocol.json').touch()
        (self.base/'neutral/test/paired.json').touch()

    def worker(self, ok=True, mode='review-worker'):
        result = subprocess.run(['bash', '-c', f'exec 9>test.lock; bash setup_qwen25_l20.sh {mode}'],
                                cwd=self.root, env=dict(os.environ, QWEN25_PYTHON=str(self.py)),
                                timeout=5, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0 if ok else 1, result)
        path = self.root/'calls'
        return path.read_text().splitlines() if path.exists() else []

    def test_only_ifeval_steering_and_natural(self):
        self.assertEqual(self.worker(), ['-u qwen25_l20.py run ifeval', '-u qwen25_natural.py run'])

    def test_no_deadlock_with_natural_queue(self):
        with (self.natural/'worker.lock').open('w') as stream:
            fcntl.flock(stream, fcntl.LOCK_EX)
            self.assertEqual(self.worker(), ['-u qwen25_l20.py run ifeval'])

    def test_preserves_completed_evaluations(self):
        for task in ('mathif', 'pbif'):
            (self.natural/task).mkdir()
            (self.natural/task/'paired.json').write_text('{}')
        self.assertEqual(self.worker(), ['-u qwen25_l20.py run ifeval'])

    def test_incomplete_reverse_sweep(self):
        (self.base/'neutral/test/paired.json').unlink()
        self.assertEqual(self.worker(ok=False), [])

    def test_priority_goes_ahead_before_reverse_completion(self):
        (self.base/'neutral/test/paired.json').unlink()
        self.assertEqual(self.worker(mode='priority-worker'),
                         ['-u qwen25_l20.py positive', '-u qwen25_natural.py run'])
