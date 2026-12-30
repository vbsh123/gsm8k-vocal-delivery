import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from v2.experiment import row_id
from v2.natural_summary import report
from v2.utils import digest, write_json


def recording(run):
    path = run / "audio/sample.wav"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"test")
    write_json(path.with_suffix(".json"), dict(clip_id="sample", audio_sha256=digest(path)))
    return digest(path)


class NaturalSummaryTest(unittest.TestCase):
    def test_partial_snapshot_uses_common_ids_and_combines_cached_and_live_scores(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "ifeval"
            styles = ["neutral", "angry"]
            records = [dict(question_id=q, order="", clip="sample", style=s) for q in ("1", "2") for s in styles]
            write_json(run / "plan.json", dict(records=records, bank={}, benchmark="ifeval", styles=styles))
            checksum = recording(run)
            for rec in records[:3]:
                answer = dict(record=rec, plan_sha256=digest(run / "plan.json"), response=rec["style"],
                              audio_sha256=checksum)
                write_json(run / "natural/answers" / (row_id(rec) + ".json"), answer)
                if rec == records[0]:
                    cached = dict(answer, metrics={"strict_prompt": False, "strict_instructions": [False, True]})
                    (run / "natural/scores.jsonl").write_text(json.dumps(cached) + "\n")
            def score(cache, bank, pending):
                self.assertEqual(len(pending), 2)
                return [dict(strict_prompt=True, strict_instructions=[True, True]) for r in pending]
            out = io.StringIO()
            with patch("v2.benchmarks.ifeval.score", score), redirect_stdout(out):
                report(run, 4)
            for part in ("75.0% complete", "1 matched prompts", "strict_prompt | 0.0% | 100.0% (+100.00)",
                         "strict_instructions | 50.0% | 100.0% (+50.00)"):
                self.assertIn(part, out.getvalue())

    def test_heldout_compares_only_completed_questions_to_historical_neutral(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "mathif"
            recs = [dict(question_id=q, order="", clip="sample", style="sad") for q in ("1", "2")]
            plan = dict(records=recs, styles=["sad"], bank={"1": {}, "2": {}}, budget=1024, benchmark="mathif")
            write_json(run / "plan.json", plan)
            write_json(run / "natural/answers" / (row_id(recs[0]) + ".json"),
                       dict(record=recs[0], response="answer", audio_sha256=recording(run), plan_sha256=digest(run / "plan.json")))
            ref = Path(tmp) / "controls.json"
            write_json(ref, {"mathif": dict(ids=["1", "2"], recipe={"max_new_tokens": 1024},
                                            neutral={"1": {"correct": 0}, "2": {"correct": 1}})})
            out = io.StringIO()
            with patch("v2.benchmarks.mathif.score", return_value=[{"correct": True}]), redirect_stdout(out):
                report(run, 2, ref)
            self.assertIn("correct | 0.0% | 100.0% (+100.00)", out.getvalue())
