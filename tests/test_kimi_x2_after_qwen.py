import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from run_queues import kimi_x2_after_qwen as queue
from v2.utils import digest, write_json


class DoubleStrengthTests(unittest.TestCase):
    def test_arms_and_resume_both_budgets(self):
        self.assertEqual(queue.long.ARMS, [("aligned", layer, 2) for layer in range(28)])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.object(queue.long, "OUT", root / "2k"), patch.object(queue.short, "OUT", root / "1k"):
                for screen in queue.SCREENS:
                    self.assertEqual(queue.pending(screen), 1792)
                q = queue.short.aligned.partition(queue.short.aligned.read(queue.short.aligned.SPLIT))["dev"][0]
                write_json(root / "1k/answers/L03" / f"{q}.json", {})
                write_json(root / "2k/screen/aligned-L0-x1" / f"{q}.json", {})
                self.assertEqual(queue.pending(queue.short), 1791)
                self.assertEqual(queue.pending(queue.long), 1792)

    def test_incomplete_qwen_never_releases_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with (patch.object(queue, "ROOT", Path("/workspace/project")),
                  patch.dict(queue.os.environ), patch.object(queue.qwen_sweep.natural, "OUT", root/"natural"),
                  patch.object(queue.qwen_sweep, "OUT", root/"sweep"), patch.object(queue, "natural_scored", return_value=True),
                  patch.object(queue.qwen_sweep, "queue") as resume, patch.object(queue, "reclaim_weights") as evict):
                with self.assertRaisesRegex(RuntimeError, "Qwen steering incomplete"):
                    queue.worker()
                resume.assert_called_once()
                evict.assert_not_called()

    def test_score_receipt_must_match_protocol_and_all_arms(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(queue.qwen_sweep, "OUT", Path(tmp)):
            protocol = Path(tmp) / "protocol.json"
            write_json(protocol, {"budget": 1024})
            for count, complete in ((5599, False), (5600, True)):
                write_json(Path(tmp) / "scored.json", dict(protocol=digest(protocol), answers=count))
                self.assertEqual(queue.sweep_scored(), complete)
            write_json(protocol, {"changed": True})
            self.assertFalse(queue.sweep_scored())

    def test_2k_summary_pairs_same_question_and_layer_to_archived_positive_one(self):
        screen = queue.long
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src, base, out = [root / k for k in ("source", "base", "out")]
            write_json(src / "plan.json", {"bank": {}})
            write_json(base / "protocol.json", {})
            (base / "vectors.pt").write_bytes(b"frozen")
            ids = ["a", "b"]
            write_json(out / "protocol.json", dict(dev=ids, base_protocol=digest(base/"protocol.json"),
                                                   vectors=digest(base/"vectors.pt")))
            controls = {(q, style): dict(response=style, metrics=dict(strict_prompt=style=="angry", loose_prompt=True))
                        for q in ids for style in ("neutral", "angry")}
            for parent, arm, text in ((out/"screen", "aligned-L1-x2", "angry"), (base/"dev", "aligned-L1-x1", "neutral")):
                write_json(parent / arm / "b.json", dict(arm=arm, q="b", response=text))
            log = io.StringIO()
            with (patch.object(screen, "BASE", base), patch.object(screen, "OUT", out),
                  patch.object(screen, "ARMS", [("aligned", 1, 2)]), patch.object(screen.aligned, "SOURCE", src),
                  patch.object(screen.aligned, "partition", return_value={"dev": ids}),
                  patch.object(screen.aligned, "prepare", return_value=({"dev": ids}, controls)), redirect_stdout(log)):
                screen.summary()
            self.assertIn("1/2 answers; 1 common", log.getvalue())
            self.assertRegex(log.getvalue(), r"L01\s+0 /\s*1\s+1 /\s*1\s+1 / 0\s+1/1")
