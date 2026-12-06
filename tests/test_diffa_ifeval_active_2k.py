import fcntl
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import diffa_ifeval_active_2k as pilot


class ActiveRunTests(unittest.TestCase):
    def test_stop_session_checks_lock_and_leaves_other_session_alive(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            code = "import time; time.sleep(60)"
            args = ["-u", "-c", code]
            opts = dict(cwd=root, start_new_session=True)
            with (root / "start.lock").open("a") as owner:
                fcntl.flock(owner, fcntl.LOCK_EX)
                job = subprocess.Popen([sys.executable, *args], pass_fds=(owner.fileno(),), **opts)
            other = subprocess.Popen([sys.executable, *args], **opts)
            try:
                with patch.object(pilot, "ROOT", root):
                    pilot.stop_session(root, args)
                self.assertLess(job.wait(timeout=3), 0)
                self.assertIsNone(other.poll())
            finally:
                for child in (job, other):
                    if child.poll() is None:
                        child.kill()
                    child.wait()

    def test_only_active_collection_and_full_buffer_x1_are_scheduled(self):
        from contextlib import ExitStack
        with tempfile.TemporaryDirectory() as temp, ExitStack() as stack:
            root = Path(temp)
            def replace(obj, key, value):
                return stack.enter_context(patch.object(obj, key, value))
            replace(pilot, "RUN", root / "ifeval")
            replace(pilot, "GATE", root / "gate")
            replace(pilot.heldout, "RUNS", root / "heldout")
            rows = [dict(style=s, clip=s) for s in ("neutral", "angry")]
            stack.enter_context(patch.object(pilot.prefix, "controls", return_value=(
                dict(records=rows), dict(collection_ids=list(range(270))), [], {}, {})))
            replace(pilot, "clip_path", lambda run, key: key)
            replace(pilot, "digest", lambda key: pilot.standard.natural.WAV_HASHES[key])
            stop = stack.enter_context(patch.object(pilot, "stop_session"))
            pause = stack.enter_context(patch.object(pilot.heldout, "pause"))
            dispatch = stack.enter_context(patch.object(pilot.subprocess, "run"))
            stack.enter_context(patch.object(pilot, "report"))
            pilot.run()
            self.assertEqual(stop.call_count, 3)
            pause.assert_called_once()
            collect, steer = [c.args[0] for c in dispatch.call_args_list]
            self.assertEqual(collect[3:5], ["v2.benchmarks.ifeval", "collect"])
            self.assertEqual(collect[-6:], ["--emotion", "angry", "--layer", "31", "--group", "active"])
            self.assertEqual(steer[3:5], ["v2.benchmarks.ifeval", "steer"])
            self.assertEqual(steer[-4:], ["--vector", str(pilot.VECTOR), "--strength", "1"])
