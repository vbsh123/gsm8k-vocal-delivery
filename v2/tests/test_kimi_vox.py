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

    def simulate_ifeval(self, *, missing_blobfile=False):
        import time
        # Emulate installed components and CUDA without accessing a GPU or the network.
        script = self.repo / 'setup_kimi_vox.sh'
        script.write_text(script.read_text().replace('/dev/shm', str(self.repo/'cache')))
        (self.repo/'cache').mkdir()
        (self.repo/'cache'/f'kimi-vox-{os.getuid()}/hf/hub/models--moonshotai--Kimi-Audio-7B-Instruct').mkdir(parents=True)
        source = self.repo/'external/Kimi-Audio/.git'
        source.mkdir(parents=True)
        git = self.repo/'git'
        git.write_text("#!/bin/bash\necho 349251e1d8f4f98d58fda59246381faecd7392e0\n")
        git.chmod(0o755)
        py = self.repo/'.venv-omni/bin/python'
        py.write_text(py.read_text().replace('/dev/shm', str(self.repo/'cache')))
        for name in ('outputs/diffa-vox-native-512/grader', '.venv-kimi-vox'):
            dest = self.repo/name/'bin/python'
            dest.parent.mkdir(exist_ok=True,parents=True)
            shutil.copy(py,dest)
        (self.repo/'.venv-kimi-vox/vox-v1.ready').touch()
        if missing_blobfile:
            overlay = self.repo / ".venv-kimi-vox/bin/python"
            with overlay.open("a") as stream:
                stream.write("if [[ $1 == -c && $2 == 'import blobfile' ]]; then exit 1; fi\n")

        with patch.dict(os.environ, PATH=str(self.repo)+":"+os.environ['PATH']):
            result = self.invoke("ifeval")
        self.assertEqual(result.returncode, 0, result.stderr)
        for _ in range(100):
            if (self.repo/'calls').exists() and 'kimi_reasoning start' in (self.repo/'calls').read_text():
                break
            time.sleep(.03)
        log = (self.out/'setup.log').read_text()
        return (self.repo / "calls").read_text(), log

    def test_cached_environment_repairs_blobfile_before_generation(self):
        calls, log = self.simulate_ifeval(missing_blobfile=True)
        install = f".venv-omni/bin/python -m pip --python {self.repo}/.venv-kimi-vox/bin/python install"
        self.assertIn(install, calls, log)
        self.assertIn("blobfile==3.0.0", calls)
        self.assertLess(calls.index(install), calls.index("kimi_written_ifeval generate"))
        self.assertNotIn("flash_attn-", calls)

    def test_priority_queue_runs_ifeval_before_reasoning(self):
        history, log = self.simulate_ifeval()
        self.assertNotIn("pip --python", history)
        calls = [s.split('v2.')[1] for s in history.splitlines() if 'v2.' in s]
        self.assertEqual(calls, ['kimi_written_ifeval check', 'kimi_written_ifeval generate',
                                 'kimi_written_ifeval score', 'kimi_reasoning check',
                                 'kimi_reasoning start'], log)

    def test_math_handoff_is_reversible_and_does_not_affect_spoken(self):
        with patch.object(runner, "OUT", self.out):
            self.assertFalse(runner.delegated(runner.TEMP))
            self.assertEqual(self.invoke("math-only").returncode, 0)
            self.assertEqual([t for t in runner.TASKS if runner.delegated(t)],
                             [runner.TRACK, runner.TEMP])
            with patch.object(runner, "SPOKEN", True):
                self.assertFalse(any(runner.delegated(t) for t in runner.TASKS))
            self.assertEqual(self.invoke("check").returncode, 0)
            self.assertIn("check --tasks bbh_multistep gsm8k math500", (self.repo/"calls").read_text())
            self.assertEqual(self.invoke("all-tasks").returncode, 0)
            self.assertFalse(any(runner.delegated(t) for t in runner.TASKS))

    def test_diffa_preflight_only_checks_two_tasks(self):
        base = self.repo / ".venv-diffa/bin/python"
        base.parent.mkdir(parents=True)
        base.write_text("""#!/bin/bash
set -eu
[[ $KIMI_REASONING_GRADER == "$0" ]]
[[ $KIMI_REASONING_PYTHON == "$PWD/.venv-kimi-written/bin/python" ]]
[[ $HF_HOME == /dev/shm/kimi-written-*/hf ]]
echo "$*" >> calls
if [[ $1 == - ]]; then cat >> calls; echo FALSE; fi
""")
        base.chmod(0o755)
        result = self.invoke("diffa-check")
        self.assertEqual(result.returncode, 0, result.stderr)
        calls = (self.repo / "calls").read_text()
        self.assertIn("check --tasks temporal_sequences tracking_shuffled_objects_three_objects", calls)
        self.assertIn("BBHScorer", calls)
        self.assertNotIn("math500", calls)
        self.assertNotIn("pip", calls)
