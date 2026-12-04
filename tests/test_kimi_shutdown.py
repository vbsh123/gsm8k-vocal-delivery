from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import subprocess
import tarfile
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from archive.packaging import kimi_shutdown as backup


class ShutdownTest(unittest.TestCase):
    def test_round_trip_delta_audio_in_zip_and_integrity(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            pod = base / "workspace"
            repo = pod / "repo"
            out = repo / "outputs"
            out.mkdir(parents=True)
            subprocess.run(["git", "init", "-q", str(repo)], check=True)
            subprocess.run(["git","-C",str(repo),"-c","user.name=test","-c","user.email=t@example.com",
                            "commit","--allow-empty","-qm","fixture"], check=True)
            (out / "local.pt").write_bytes(b"existing")
            (out / "other-task.data").write_bytes(b"new payload")
            (out / "duplicate").write_bytes(b"new payload")
            (out / "alias").symlink_to("duplicate")
            (pod / ".env").write_text("excluded")
            (pod / "prior.zip").parent.mkdir(exist_ok=True)
            wav = b"archived audio"
            with ZipFile(pod / "prior.zip", "w") as z:
                z.writestr("some/audio.wav", wav)
            (out / "run_config.json").write_text(json.dumps({"audio_sha256":sha256(wav).hexdigest()}))
            known_hash = backup.file_sha(out / "local.pt")
            downloads = base / "downloads"
            loc = downloads / "emotional-audio/10-instruction-following/04-provenance/kimi-shutdown-local-files.json"
            loc.parent.mkdir(parents=True)
            loc.write_text(json.dumps({known_hash:"local-copy"}))
            (downloads / "local-copy").write_bytes(b"existing")
            with redirect_stdout(StringIO()), patch.object(backup, "check_sweep", return_value=dict(missing=[], generations=15680, expected=15680)):
                backup.pack(pod, repo, {known_hash})
                archive, = pod.glob("kimi-shutdown-*.tar.gz")
                backup.verify(archive, downloads)
            with tarfile.open(archive) as z:
                manifest = json.load(z.extractfile(backup.RECEIPT))
            self.assertEqual(manifest["files"]["repo/outputs/local.pt"][2], "@local")
            self.assertEqual(manifest["audio_in_archives"][sha256(wav).hexdigest()], ["prior.zip","some/audio.wav"])
            self.assertEqual(manifest["links"]["repo/outputs/alias"], "duplicate")
            self.assertIn(".env",manifest["excluded"])
            (downloads/"local-copy").write_bytes(b"corrupted")
            with self.assertRaisesRegex(ValueError,"Local dependency changed"):
                backup.verify(archive, downloads)
