import unittest
from unittest.mock import patch

import diffa_mathif_strength_transfer as sweep


class MathIFStrengthTest(unittest.TestCase):
    def test_second_target_starts_after_releasing_first_job_lock(self):
        from contextlib import contextmanager
        import sys

        held = []
        @contextmanager
        def job_lock(folder):
            held.append(folder)
            try:
                yield
            finally:
                held.pop()

        def restart(executable, argv):
            self.assertFalse(held)
            self.assertEqual(argv[-3:], ["run", "--targets", "mathif"])
            raise SystemExit(0)

        with patch.object(sys, "argv", ["sweep", "run"]), patch.object(sweep.steer, "job_lock", job_lock), \
                patch.object(sweep, "prepare", return_value=({"records": []}, {}, None)), \
                patch.object(sweep, "run") as run, patch.object(sweep.os, "execv", restart):
            with self.assertRaises(SystemExit):
                sweep.main()
            self.assertEqual([c.args[0] for c in run.call_args_list], ["ifbench"])

    def test_grid_keeps_target_audio_and_prompt_and_reuses_mathif_x1(self):
        for task, count, scales in (("ifbench", 150, {0.5, 1., 1.5}), ("mathif", 210, {0.5, 1.5})):
            records = [dict(question_id=str(i), condition="angry-x1", prompt=f"task {i}",
                            audio_sha256="neutral", vector_style="angry") for i in range(count)]
            original = dict(records=records, test_ids=[r["question_id"] for r in records])
            plan = sweep.recipe_for(task, original)
            self.assertEqual(plan["test_ids"], original["test_ids"])
            self.assertEqual(len(plan["records"]), len(scales)*count)
            self.assertEqual(set(plan["mathif_strengths"].values()), scales)
            self.assertEqual(len({(r["question_id"], r["condition"]) for r in plan["records"]}), len(plan["records"]))
            for row in plan["records"]:
                self.assertEqual((row["audio_sha256"], row["prompt"]), ("neutral", "task " + row["question_id"]))
                self.assertIn(row["vector_style"], plan["mathif_strengths"])
            self.assertEqual(records[0]["vector_style"], "angry")

    def test_summary_pairs_each_scale_with_neutral_and_local_vector(self):
        import io
        import json
        import tempfile
        from contextlib import redirect_stdout
        from pathlib import Path

        tasks = sweep.tasks
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            within, base = root / "within", root / "base"
            within.mkdir()
            base.mkdir()
            for folder in [base, within]:
                (folder / "deliveries.jsonl").write_text("")
                (folder / "run_config.json").write_text(json.dumps({"bank":{"q":{}}}))
            protocol = sweep.recipe_for("ifbench", {"records":[dict(question_id="q")], "test_ids":["q"]})
            plan = dict(protocol, vector_sha256="frozen", within_folder=str(within),
                        within_sha256=tasks.steer.digest(within/"deliveries.jsonl"),
                        within_config_sha256=tasks.steer.digest(within/"run_config.json"),
                        source_sha256=tasks.steer.digest(base/"run_config.json"),
                        controls_sha256=tasks.steer.digest(base/"deliveries.jsonl"), primary_metric="loose_prompt")
            def rows(folder, config):
                if folder == root:
                    return {("q",r["condition"]):dict(response="1", vectors_sha256="frozen", steered_forwards=1)
                            for r in config["records"]}
                arms = [tasks.LABEL] if folder == within else ["neutral","angry"]
                return {("q", arm):dict(response="0") for arm in arms}
            def score(task, items, responses):
                return {"loose_prompt":list(map(int,responses))}
            with patch.dict(tasks.BASE, ifbench=base), patch.object(tasks.steer, "saved", rows), \
                    patch.object(tasks,"score",score), redirect_stdout(io.StringIO()):
                tasks.summary("ifbench", root, plan)
            pairs = json.loads((root/"summary.json").read_text())["comparisons"]
            for row in plan["records"]:
                self.assertIn("loose_prompt/" + row["condition"], pairs)
                self.assertIn("loose_prompt/" + row["condition"] + "_vs_within", pairs)
