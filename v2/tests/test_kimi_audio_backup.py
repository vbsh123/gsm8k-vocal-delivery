import fcntl
from hashlib import sha256
import json
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch

from v2 import kimi_audio_backup as audio


class BackupTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.output = self.root / "audio.tar.gz"
        (self.root / "worker.lock").touch()
        tasks = patch.object(audio, "EXPECTED", {"gsm8k": 1})
        tasks.start()
        self.addCleanup(tasks.stop)
        key = "a" * 64
        self.base = self.root / "gsm8k" / "audio" / key
        self.base.parent.mkdir(parents=True)
        (self.root / "gsm8k" / "plan.json").write_text(json.dumps(dict(
            model="kimi", benchmark="gsm8k", placement="spoken", requests={key: {}})))
        self.wav = self.base.with_suffix(".wav")
        self.wav.write_bytes(b"example")
        self.base.with_suffix(".json").write_text(json.dumps(dict(
            clip_id=key, audio_sha256=sha256(b"example").hexdigest())))

    def test_waits_for_worker_and_only_archives_planned_audio(self):
        (self.root / "gsm8k" / "audio" / "other.txt").write_text("ignored")
        with patch.object(fcntl, "flock", wraps=fcntl.flock) as lock:
            audio.backup(self.root, self.output)
            self.assertEqual(lock.call_args.args[1], fcntl.LOCK_SH)
        with tarfile.open(self.output) as archive:
            self.assertEqual(len(archive.getnames()), 3)
            self.assertEqual(archive.extractfile(str(self.wav.relative_to(self.root))).read(), b"example")
        with self.assertRaises(FileExistsError):
            audio.backup(self.root, self.output)

    def test_failure_leaves_no_partial_archive(self):
        self.wav.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "receipt"):
            audio.backup(self.root, self.output)
        self.assertFalse(self.output.exists())
        self.wav.unlink()
        with self.assertRaisesRegex(ValueError, "1 missing"):
            audio.backup(self.root, self.output)
        self.assertFalse(self.output.exists())

    def test_equal_counts_do_not_mask_a_wrong_recording(self):
        self.wav.rename(self.wav.with_name("wrong.wav"))
        with self.assertRaisesRegex(ValueError, "1 missing, 1 unexpected"):
            audio.backup(self.root, self.output)
        self.assertFalse(self.output.exists())

    def test_gsm_only_never_reads_other_tasks(self):
        with patch.dict(audio.EXPECTED, bbh_multistep=1250):
            audio.backup(self.root, self.output, gsm_only=True)
        with tarfile.open(self.output) as archive:
            self.assertTrue(all(n.startswith("gsm8k/") for n in archive.getnames()))
