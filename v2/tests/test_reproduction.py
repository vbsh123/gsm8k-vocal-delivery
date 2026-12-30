"""Regression tests for the paper audit, without model weights or network access."""
import io
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch

from v2 import evaluation, experiment, natural_summary, split_reasoning
from v2.benchmarks import ifeval
from v2.cohort import ifeval_ids, matched, natural_records
from v2.paper_results import paired_result, reasoning_groups
from v2.transfer_means import changes
from v2.utils import digest, write_json
from v2.workflow import main


class Reproduction(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_matched_by_identity_not_prefix(self):
        ids = ifeval_ids()
        self.assertEqual((len(ids), len(ifeval_ids(delivery=True))), (254, 508))
        group = dict.fromkeys(["extra", *sorted(ids)], 0)
        self.assertEqual(set(matched(group)), ids)
        records = [dict(question_id=q, order="") for q in group]
        before = [dict(strict_prompt=False) for q in group]
        data = dict(rows=records, controls={"neutral": before})
        edits = [dict(record=r, metrics=dict(strict_prompt=r["question_id"] == "extra")) for r in records]
        values, _ = changes("ifeval", data, edits, paper=True)
        self.assertEqual(values, [0]*254)
        group.pop(next(iter(ids)))
        with self.assertRaisesRegex(ValueError, "Missing"):
            matched(group)

    def test_pooled_paired_result(self):
        key = "strict_instructions"
        a = {"x": {key: [0, 1]}, "y": {key: [0]}}
        b = {"y": {key: [1]}, "x": {key: [0, 1]}}
        result = paired_result("ifeval", "arm", "neutral", key, a, b)
        self.assertEqual((result["units"], result["N"], result["p"]), (3, 2, 1))
        self.assertAlmostEqual(result["score"], 200/3)
        with self.assertRaisesRegex(ValueError, "Unmatched"):
            paired_result("ifeval", "arm", "neutral", key, a, {"x": b["x"]})

    def test_full_delivery_does_not_expand_steering(self):
        import json

        main("gsm8k_full", ["prepare", "--run", str(self.root), "--model", "diffa",
                            "--placement", "flipped", "--full-delivery"])
        plan = json.loads((self.root / "plan.json").read_text())
        heldout = plan["reasoning_split"]["test_ids"]
        self.assertEqual(len(natural_records(plan)), 2*1319)
        self.assertTrue(all("answer" in row for row in plan["bank"].values()))
        self.assertEqual(len(evaluation.intervention_records(plan, {"target_ids": heldout})), 660)
        with self.assertRaisesRegex(ValueError, "fitting"):
            evaluation.intervention_records(plan, {"target_ids": list(plan["bank"])})

    def test_missing_or_different_neutral(self):
        with self.assertRaisesRegex(ValueError, "steering IDs"):
            list(reasoning_groups("tracking", 2, {"neutral": {}}, {}, {"neutral": {"x": 1, "y": 0}}))
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            list(reasoning_groups("tracking", 2, {"neutral": {"x": 1}}, {"neutral": {"x": 0}}, {}))

    def test_bad_vectors(self):
        spec = dict(group="answer", model="diffa", layer=31)
        for v in (torch.ones(1), torch.ones(1, 4096), torch.zeros(4096),
                  torch.full((4096,), float("nan")), torch.full((4096,), float("inf"))):
            with self.assertRaises(ValueError):
                experiment.validate_vector(dict(spec, direction=v), "diffa")
        experiment.validate_vector(dict(spec, direction=torch.ones(4096)), "diffa")

    def test_out_of_split_and_receipts(self):
        audio = self.root / "audio/clip.wav"
        audio.parent.mkdir()
        audio.write_bytes(b"audio")
        write_json(audio.with_suffix(".json"), dict(clip_id="clip", audio_sha256=digest(audio)))
        records = [dict(question_id=q, order="", style="neutral", clip="clip") for q in ("test", "fit")]
        files = [self.root / (experiment.row_id(r) + ".json") for r in records]
        for path, record in zip(files, records):
            write_json(path, dict(record=record, response="ok", audio_sha256=digest(audio),
                                  plan_sha256="plan", intervention_sha256="v1"))

        def load(paths, intervention="v1"):
            return evaluation.load_answers(paths, records[:1], "plan", run=self.root,
                                           intervention=intervention, complete=True)

        self.assertEqual(len(load(files[:1])), 1)
        for paths in ([], files, files[1:]):
            with self.assertRaisesRegex(ValueError, "out-of-split"):
                load(paths)
        with self.assertRaisesRegex(ValueError, "intervention"):
            load(files[:1], "v2")
        audio.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "Audio differs"):
            load(files[:1])

    def test_heldout_progress_and_unpaired_metrics(self):
        for styles in (["sad", "neutral"], ["sad"]):
            records = [dict(style=s, question_id=q) for q in ["fit", "test"] for s in styles]
            write_json(self.root / "plan.json", dict(styles=styles, records=records,
                       reasoning_split={"test_ids": ["test"]}))
            path = self.root / "natural/answers/example.json"
            write_json(path, {})
            metrics = {("", s, "test"): dict(correct=s == "sad") for s in styles}
            out = io.StringIO()
            with patch.object(natural_summary, "snapshot_scores", return_value=metrics), redirect_stdout(out):
                natural_summary.report(self.root, len(styles))
            if "neutral" in styles:
                self.assertIn("correct | 0.0% | 100.0% (+100.00)", out.getvalue())
            else:
                self.assertIn("correct | 100.0%", out.getvalue())
                self.assertNotIn("vs neutral", out.getvalue())

    def test_ifeval_rejects_modified_release(self):
        first = next(iter(ifeval.CHECKSUMS))
        path = self.root / "instruction_following_eval" / first
        path.parent.mkdir(parents=True)
        path.write_text("changed")
        with self.assertRaisesRegex(ValueError, "checksum"):
            ifeval.release(self.root)

    def test_ifeval_rejects_foreign_import(self):
        bad = SimpleNamespace(__file__="/other/instructions.py")
        with patch.dict(sys.modules, {"instruction_following_eval.instructions": bad,
                                     "langdetect": SimpleNamespace(DetectorFactory=object())}), \
                patch.object(ifeval, "release", return_value=self.root):
            with self.assertRaisesRegex(RuntimeError, "Another IFEval"):
                ifeval.official_scorer(self.root)

    def test_pidfd_unavailable_never_signals_by_pid(self):
        with patch.object(split_reasoning, "original_worker", return_value=True), \
                patch.object(split_reasoning, "os", SimpleNamespace()), \
                patch.object(Path, "glob", return_value=[Path("/proc/42")]):
            split_reasoning.handoff()
