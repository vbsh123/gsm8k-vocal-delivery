import fcntl
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from run_queues import if_overnight as queue


class ActiveQueueTests(unittest.TestCase):
    def test_completed_pilot_and_queue_use_same_artifact_paths(self):
        pilot = "ifeval", "angry"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runs = root / "outputs/v2/diffa-flipped-standard-steering-2048"
            with (
                patch.object(queue, "ROOT", root),
                patch.object(queue, "OUTPUTS", root / "outputs/v2"),
                patch.dict(queue.RUNS, diffa=runs),
                patch.object(queue, "prepare") as prepare,
                patch.object(queue, "benchmark") as stage,
                patch.object(queue.subprocess, "run") as score,
            ):
                queue.worker("diffa", "active")
            self.assertEqual([c.args for c in prepare.call_args_list],
                             [("diffa", t) for t in queue.TASKS])
            arms = [(t, e) for t in queue.TASKS for e in queue.EMOTIONS]
            self.assertEqual(arms[0], pilot)
            self.assertEqual(len(stage.call_args_list), 2 * len(arms))
            self.assertEqual(score.call_count, len(arms))
            for i, (task, emotion) in enumerate(arms):
                collect, steer = [c.args for c in stage.call_args_list[2*i:2*i+2]]
                run = runs / task
                self.assertEqual(collect[1:], (task, "collect", run, "--split", str(run / "split.json"),
                                               "--emotion", emotion, "--layer", "31", "--group", "active"))
                vector = run / "vectors" / f"{emotion}-L31-active" / "direction.pt"
                self.assertEqual(steer[1:], (task, "steer", run, "--vector", str(vector), "--strength", "1"))
                self.assertEqual(score.call_args_list[i].args[0][-4:], ["score", task, emotion, "--active-block"])

    def test_x2_waits_for_existing_ifeval_jobs_before_prepare(self):
        from contextlib import contextmanager

        acquired = []

        @contextmanager
        def record_lock(path, wait=False):
            acquired.append((path, wait))
            yield

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with (
                patch.object(queue, "ROOT", root), patch.object(queue, "OUTPUTS", root),
                patch.dict(queue.RUNS, diffa=root), patch.object(queue, "lock", record_lock),
                patch("diffa_ifeval_terrified_strength.OUT", root / "strength"),
                patch("diffa_ifeval_cross_budget.OUT", root / "frozen"),
                patch.object(queue, "prepare", side_effect=lambda *args: acquired.append("prepare")),
                patch.object(queue, "benchmark"), patch.object(queue.subprocess, "run"),
            ):
                queue.worker("diffa", "active", 2)
            waits = [entry for entry in acquired[:acquired.index("prepare")] if entry[1]]
            self.assertEqual(waits[:5], [(root / p, True) for p in (
                "strength/start.lock", "strength/worker.lock", "frozen/start.lock",
                "frozen/worker.lock", "ifeval/.lock",
            )])

    def test_active_start_has_separate_lock_and_forwards_option(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(queue, "OUTPUTS", Path(tmp)):
            base = queue.queue_folder("diffa", "active")
            self.assertNotEqual(base, queue.queue_folder("diffa", "answer"))
            with patch.object(queue.subprocess, "Popen") as spawn:
                queue.start("diffa", "active")
                self.assertEqual(spawn.call_args.args[0][-3:], ["diffa", "run", "--active-block"])
                with (base / "start.lock").open("a") as owner:
                    fcntl.flock(owner, fcntl.LOCK_EX)
                    queue.start("diffa", "active")
                self.assertEqual(spawn.call_count, 1)

    def test_1k_scores_gate_all_16_active_x1p5_arms(self):
        from run_queues import flipped_heldout

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with (
                patch.object(queue, "ROOT", root), patch.object(queue, "OUTPUTS", root),
                patch("diffa_ifeval_terrified_strength.OUT", root / "pilot"),
                patch.object(flipped_heldout, "finish_scored") as finish,
                patch.object(queue, "prepare") as prepare, patch.object(queue, "benchmark") as stage,
                patch.object(queue.subprocess, "run") as score,
            ):
                finish.side_effect = RuntimeError("Incomplete 1k")
                with self.assertRaisesRegex(RuntimeError, "Incomplete 1k"):
                    queue.worker("diffa", "active", 1.5, True)
                prepare.assert_not_called()
                stage.assert_not_called()
                finish.side_effect = None
                queue.worker("diffa", "active", 1.5, True)
                stages = [c.args for c in stage.call_args_list]
                self.assertEqual(len(stages), 32)
                for collect, steer in zip(stages[::2], stages[1::2]):
                    self.assertEqual(collect[-2:], ("--group", "active"))
                    self.assertEqual(steer[-2:], ("--strength", "1.5"))
                self.assertEqual(score.call_count, 16)
                self.assertTrue(all(c.args[0][-2:] == ["--strength", "1.5"] for c in score.call_args_list))
                self.assertNotEqual(queue.queue_folder("diffa", "active", 1.5), queue.queue_folder("diffa", "active"))
                with patch.object(queue.subprocess, "Popen") as spawn:
                    queue.start("diffa", "active", 1.5, True)
                    self.assertEqual(spawn.call_args.args[0][-4:], ["--active-block", "--strength", "1.5", "--finish-1k-first"])

    def test_live_scores_pair_only_saved_prompt_and_preserve_final_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = root / "ifeval"
            records = [dict(question_id=q, order="", style="neutral") for q in ("a", "b")]
            queue.write_json(run / "plan.json", dict(records=records, bank={}))
            queue.write_json(run / "split.json", dict(test_ids=["a", "b"]))
            arm = run / "steered/terrified-L31-active-all-x1"
            def save(r):
                path = arm / "answers" / (queue.row_id(r) + ".json")
                queue.write_json(path, dict(record=r, response="pass", plan_sha256=queue.digest(run / "plan.json"),
                                            audio_sha256=queue.natural.WAV_HASHES["neutral"]))
                return path
            neutral = {queue.row_id(r): {"strict_prompt": r["question_id"] == "a"} for r in records}
            ref = {"tasks": {"ifeval": dict(neutral=neutral, source_plan_sha256="test")}}
            with (
                patch.dict(queue.RUNS, diffa=root),
                patch.object(queue, "reference", return_value=ref),
                patch.object(queue, "import_module") as module,
            ):
                module.return_value.score.side_effect = lambda cache, bank, rows: [
                    dict(strict_prompt=True) for _ in rows]
                result = queue.score_direction("ifeval", "terrified", "active", snapshot=[save(records[1])])
                self.assertEqual(result[0]["gain_pp"], 100)
                self.assertFalse((arm / "paired-summary.json").exists())
                self.assertFalse((arm / "scores.jsonl").exists())
                save(records[0])
                queue.score_direction("ifeval", "terrified", "active")
                self.assertEqual(queue.read(arm / "paired-summary.json")["results"][0]["gain_pp"], 50)
