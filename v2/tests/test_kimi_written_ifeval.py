import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from v2 import kimi_written_ifeval as job


class WrittenIFEval(unittest.TestCase):
    def test_exact_cohort_clips_and_unchanged_text(self):
        split = json.loads(job.SPLIT.read_text())
        ids = split["collection_ids"] + split["test_ids"]
        self.assertEqual([254, 254], [len(split[key]) for key in ("collection_ids", "test_ids")])
        bank = {q: dict(prompt="Original text " + q, instruction_id_list=["a"]*(1+(i<258)))
                for i,q in enumerate(ids)}
        bank["extra"] = {}
        with TemporaryDirectory() as temp:
            root = Path(temp)
            bundle = root / "mock.zip"
            with ZipFile(bundle, "w"):
                pass
            clips = {s: s for s in job.STYLES_ALL}
            with patch.object(job, "BUNDLE", bundle), patch.object(job, "OUT", root), \
                    patch.object(job.ifeval, "examples", return_value=bank), \
                    patch.object(job, "written_audio", return_value=clips):
                plan = job.prepare()
                self.assertEqual(plan,job.prepare())
                self.assertEqual((plan["budget"],plan["seed"],plan["input_order"]),(1024,42,"text-first"))
                self.assertEqual(set(plan["bank"]),set(ids))
                self.assertEqual(len(plan["records"]),2540)
                self.assertNotIn("reasoning_split",plan)
                for r in plan["records"]:
                    self.assertEqual(r["clip"],r["style"])
                    self.assertEqual(r["prompt"],bank[r["question_id"]]["prompt"])
                with self.assertRaisesRegex(ValueError, "Awaiting complete"):
                    job.score(plan,root,root/"archive")

    def test_instruction_pooling_and_emotion_mean(self):
        rows = []
        for style in job.STYLES_ALL:
            for flags in [[True], [False,style=="happy",False]]:
                metrics = {k: flags if k.endswith("instructions") else all(flags) for k in job.METRICS}
                rows.append(dict(record=dict(style=style),metrics=metrics))
        rates = job.aggregate(rows)
        self.assertEqual(rates["neutral"]["strict_instructions"],25)
        self.assertEqual(rates["happy"]["strict_instructions"],50)
        self.assertEqual(rates["emotional"]["strict_instructions"],31.25)
        self.assertEqual(rates["emotional"]["loose_prompt"],50)

    def test_grader_import_has_no_torch_dependency(self):
        subprocess.run([sys.executable,"-S","-c",
                        "from v2.bbh_scorer import BBHScorer; import v2.kimi_reasoning"],
                       cwd=job.ROOT,check=True)
