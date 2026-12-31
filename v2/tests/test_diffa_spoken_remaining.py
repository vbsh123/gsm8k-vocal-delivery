import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from v2 import diffa_spoken_remaining as job


class DiffaRemaining(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        root = self.base / "repo"
        split = json.loads(job.SPLIT.read_bytes())
        prior = split["collection_ids"] + split["test_ids"]
        self.ids = [f"extra_{i}" for i in range(33)]
        self.examples = {q: {"prompt": "Never include this in the wrapper"} for q in prior + self.ids}
        self.out = root / "outputs/diffa-spoken-ifeval-remaining33"
        src = self.base / "kimi-ifeval-33.zip"
        self.index = {}
        with ZipFile(src, "w") as archive:
            for q in self.ids:
                for style in job.STYLES_ALL:
                    name = f"{q}/{style}.wav"
                    archive.writestr(name, name.encode())
                    self.index[name] = hashlib.sha256(name.encode()).hexdigest()
        h = hashlib.sha256(json.dumps(self.index, sort_keys=True).encode()).hexdigest()
        for ctx in [patch.object(job.ifeval, "examples", return_value=self.examples),
                    patch.multiple(job, ROOT=root, OUT=self.out, SOURCE=src, INDEX=h)]:
            ctx.start()
            self.addCleanup(ctx.stop)

    def test_complement_and_frozen_settings(self):
        plan = job.prepare()
        self.assertEqual(set(plan["bank"]), set(self.ids))
        self.assertEqual((plan["model"],plan["placement"],plan["budget"],plan["seed"]),
                         ("diffa","spoken",1024,42))
        self.assertEqual(len(plan["records"]),165)
        self.assertEqual({r["prompt"] for r in plan["records"]},{"Follow the instructions in the audio."})
        job.SOURCE.unlink()
        self.assertEqual(plan, job.prepare())
        (self.out / "audio/extra_0-angry.wav").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError,"differ"):
            job.prepare()

    def test_host_files_and_terrified_archive(self):
        job.SOURCE.unlink()
        original = job.ROOT / "outputs/azure-spoken-ifeval"
        original.mkdir(parents=True)
        with ZipFile(self.base / "diffa-ifeval-33-terrified.zip","w") as extra:
            for i,q in enumerate(self.ids,508):
                for style in job.STYLES_ALL:
                    name = f"{q}/{style}.wav"
                    if style == "terrified":
                        extra.writestr(name, name.encode())
                    else:
                        (original / f"q{i:05d}-azure-{style}.wav").write_bytes(name.encode())
        self.assertEqual(len(job.prepare()["audio"]),165)

    def test_does_not_launch_if_audio_missing(self):
        job.SOURCE.unlink()
        with patch.object(job.subprocess,"Popen") as process:
            with self.assertRaises(FileNotFoundError):
                job.start()
            process.assert_not_called()
