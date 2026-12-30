"""CPU checks for Vox's isolated written queue and its shared host locks."""
import fcntl
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from v2 import kimi_reasoning as runner


class VoxSetup(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.repo = Path(tmp.name) / "repo"
        self.repo.mkdir()
        self.out = self.repo / "outputs/kimi-written-reasoning-L22"
        self.out.mkdir(parents=True)
        shutil.copyfile(runner.ROOT / "setup_kimi_vox.sh", self.repo / "setup_kimi_vox.sh")
        self.bundle = self.repo.parent / runner.BUNDLE.name
        self.bundle.write_bytes(b"bundle")
        for name in (".venv-omni", "outputs/diffa-vox-native-512/grader"):
            python = self.repo / name / "bin/python"
            python.parent.mkdir(parents=True)
            python.write_text("""#!/bin/bash
set -eu
[[ $HF_HOME == /dev/shm/* && $HF_HUB_CACHE == "$HF_HOME/hub" ]]
[[ $KIMI_REASONING_PYTHON == "$PWD/.venv-kimi-vox/bin/python" ]]
[[ $KIMI_REASONING_GRADER == "$PWD/outputs/diffa-vox-native-512/grader/bin/python" ]]
echo "$0 $*" >> calls
if [[ $1 == - ]]; then cat >/dev/null; echo TRUE; fi
""")
            python.chmod(0o755)

    def invoke(self, action):
        return subprocess.run(["bash", "setup_kimi_vox.sh", action], cwd=self.repo,
                              capture_output=True, text=True, timeout=10)

    def test_preflight_does_not_install_or_launch(self):
        result = self.invoke("check")
        self.assertEqual(result.returncode, 0, result.stderr)
        calls = (self.repo / "calls").read_text()
        self.assertIn("v2.kimi_reasoning check", calls)
        self.assertIn("grader/bin/python -", calls)
        self.assertNotIn("pip", calls)
        self.assertNotIn("--spoken", calls)
        self.assertNotIn("start", calls)

    def test_summary_and_scoring_do_not_need_archive_or_setup(self):
        self.bundle.unlink()
        for action in ("summary", "score", "export"):
            self.assertEqual(self.invoke(action).returncode, 0)
        calls = (self.repo / "calls").read_text()
        self.assertIn("grader/bin/python -m v2.kimi_reasoning score", calls)
        self.assertNotIn("--spoken", calls)
        self.assertNotEqual(self.invoke("start").returncode, 0)

    def test_duplicate_start_stops_before_install(self):
        for name in ("setup.lock", "worker.lock"):
            with (self.out / name).open("a") as lease:
                fcntl.flock(lease, fcntl.LOCK_EX)
                self.assertIn("already running", self.invoke("start").stdout)
        self.assertFalse((self.repo / "calls").exists())

    def test_grader_setting_does_not_change_generation(self):
        with patch.dict(os.environ, KIMI_REASONING_GRADER="/vox/grade"), \
                patch.object(runner.subprocess, "run") as run:
            runner.run_round("gsm8k", "happy")
        generate, score = (call.args[0] for call in run.call_args_list)
        self.assertEqual(generate[0], runner.sys.executable)
        self.assertEqual(score[0], Path("/vox/grade"))
        self.assertNotIn("--spoken", generate + score)
