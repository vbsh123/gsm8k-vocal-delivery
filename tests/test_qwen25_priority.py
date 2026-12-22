from contextlib import ExitStack
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch

from run_queues import qwen25_priority as handoff
from v2.utils import lock


WORKER = """
import fcntl, subprocess, sys, time
from pathlib import Path
def hold(path):
    stream = open(path, 'a')
    fcntl.flock(stream, fcntl.LOCK_EX)
    return stream
if 'generate' in sys.argv:
    gpu = hold('outputs/jenny-task-vectors.lock')
    Path('ready').touch()
    time.sleep(8)
else:
    lease = hold(LEASE_PATH)
    marker = Path('outputs/kimi-spoken-1k-divergence-all/top4-reverse/resume-strengths')
    if 'kimi_top_reverse' in __file__:
        marker.touch()
    try:
        cmd = ['generate' if a in ('worker', 'run') else a for a in sys.argv[1:]]
        r = subprocess.run([sys.executable, '-u', __file__, *cmd])
    finally:
        if marker.exists():
            Path('restarted').touch()
    sys.exit(0 if r.returncode == -15 else 1)
"""


class KimiHandoff(unittest.TestCase):
    def setUp(self):
        ctx = ExitStack()
        self.addCleanup(ctx.close)
        self.root = Path(ctx.enter_context(TemporaryDirectory())).resolve()
        ctx.enter_context(patch.multiple(handoff, ROOT=self.root, KIMI_PYTHON=Path(sys.executable)))

    def check_worker(self, job):
        lease, script, flags = job
        lease.parent.mkdir(parents=True, exist_ok=True)
        path = self.root/script
        path.write_text(f'LEASE_PATH={str(lease)!r}\n' + WORKER)
        action = 'run' if 'bidirectional' in script else 'worker'
        prefix = ['kimi'] if script == 'divergence_strengths.py' else []
        with subprocess.Popen([sys.executable, '-u', path, *prefix, action, *flags],
                              cwd=self.root, start_new_session=True) as worker:
            deadline = time.monotonic() + 3
            while not (self.root/'ready').exists() and time.monotonic() < deadline:
                time.sleep(.02)
            self.assertTrue((self.root/'ready').exists())
            with self.assertRaisesRegex(ValueError, 'Qwen failure'):
                with handoff.priority(timeout=4):
                    self.assertEqual(worker.wait(timeout=2), 0)
                    with lock(self.root/'outputs/jenny-task-vectors.lock'):
                        with self.assertRaises(BlockingIOError), lock(lease):
                            self.fail('Kimi launches should be blocked')
                    raise ValueError('Qwen failure')
            self.assertFalse((self.root/'restarted').exists())
            with lock(lease):
                pass

    def test_l23_stays_stopped(self):
        self.check_worker(handoff.jobs()[0])

    def test_shortlist_stays_stopped(self):
        self.check_worker(handoff.jobs()[1])

    def test_bidirectional_dev(self):
        self.check_worker(handoff.jobs()[2])

    def test_strengths_stay_stopped(self):
        self.check_worker(handoff.jobs()[3])

    def test_unknown_lock_holder_is_not_signalled(self):
        with lock(handoff.jobs()[-1][0]), lock(self.root/'outputs/jenny-task-vectors.lock'), \
                patch.object(handoff.os, 'kill') as kill, \
                patch.object(handoff.signal, 'pidfd_send_signal', create=True) as send:
            with self.assertRaisesRegex(RuntimeError, 'safely take over'), handoff.priority(timeout=.1):
                self.fail('Unverified worker')
            kill.assert_not_called()
            send.assert_not_called()

    def test_pause_only_reverse_generator_with_both_locks(self):
        base = self.root/'outputs/reverse'
        base.mkdir(parents=True)
        path = self.root/'qwen25_reverse.py'
        path.write_text("""
import fcntl, time
from pathlib import Path
gpu = open('outputs/jenny-task-vectors.lock', 'a')
lease = open('outputs/reverse/worker.lock', 'a')
fcntl.flock(gpu, fcntl.LOCK_EX)
fcntl.flock(lease, fcntl.LOCK_EX)
Path('ready').touch()
time.sleep(6)
""")
        with subprocess.Popen([sys.executable, '-u', path.name, 'run'], cwd=self.root) as worker:
            deadline = time.monotonic() + 3
            while not (self.root/'ready').exists() and time.monotonic() < deadline:
                time.sleep(.02)
            self.assertTrue((self.root/'ready').exists())
            handoff.pause_reverse(self.root/'outputs/unrelated')
            self.assertIsNone(worker.poll())
            handoff.pause_reverse(base)
            self.assertEqual(worker.wait(timeout=2), -15)

    def test_refit_stops_old_layers_and_double_only(self):
        layers = self.root/'layers'
        double = self.root/'x2'
        for folder, script, action in ((layers, 'qwen25_layers.py', 'layers'), (double, 'qwen25_l20.py', 'x2')):
            folder.mkdir()
            (self.root/'outputs').mkdir(exist_ok=True)
            path = self.root/script
            path.write_text("""
import fcntl, sys, time
from pathlib import Path
action = sys.argv[1]
lease = open(action + '/worker.lock', 'a')
fcntl.flock(lease, fcntl.LOCK_EX)
if action == 'x2':
    gpu = open('outputs/jenny-task-vectors.lock', 'a')
    fcntl.flock(gpu, fcntl.LOCK_EX)
Path(action, 'ready').touch()
time.sleep(5)
""")
            with subprocess.Popen([sys.executable, '-u', path.name, action], cwd=self.root) as worker:
                deadline = time.monotonic() + 3
                while not (folder/'ready').exists() and time.monotonic() < deadline:
                    time.sleep(.02)
                self.assertTrue((folder/'ready').exists())
                handoff.pause_old_sweeps(double, layers)
                self.assertIsNone(worker.poll())
                handoff.pause_old_sweeps(layers, double)
                self.assertEqual(worker.wait(timeout=2), -15)
