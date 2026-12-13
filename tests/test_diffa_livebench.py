from contextlib import redirect_stdout
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import diffa_ifbench_controls as control
import diffa_livebench as pilot
from v2.benchmarks import livebench as lb
from v2.utils import digest, lock, write_json


class LiveBenchTests(unittest.TestCase):
    def test_separate_dates_balanced_tasks_and_preserved_input(self):
        rows = [
            dict(task=task, question_id=f"{date}-{task}-{i}", livebench_release_date=date,
                 turns=[f"  {date} {task} {i}\n"], kwargs=[dict(n=3, other=None)],
                 instruction_id_list=["rule"])
            for date in (lb.JUNE, lb.NOVEMBER) for task in lb.TASKS for i in range(50)
        ]
        bank = lb.cohort(rows, lb.NOVEMBER)
        self.assertEqual(len(bank), 200)
        self.assertEqual([r["task"] for r in bank.values()], list(lb.TASKS) * 50)
        first = next(iter(bank.values()))
        self.assertEqual(first["kwargs"], [dict(n=3)])
        self.assertEqual(first["prompt"], "  2024-11-25 summarize 0\n")
        with self.assertRaises(ValueError):
            lb.cohort(rows[:-1], lb.NOVEMBER)
        with self.assertRaises(ValueError):
            lb.cohort(rows + [rows[-1]], lb.NOVEMBER)

    def test_partial_credit_is_per_prompt(self):
        evaluator = Mock()
        evaluator.test_instruction_following_strict.return_value.follow_instruction_list = [True, False]
        item = dict(question_id="a", prompt="p", instruction_id_list=["a", "b"], kwargs=[{}, {}])
        with patch.object(lb, "official_scorer", return_value=evaluator):
            result, = lb.score(None, {"a": item}, [dict(question_id="a", response="r")])
        self.assertEqual(result, dict(livebench=0.25, strict_prompt=False, strict_instructions=[True, False]))

    def test_preflight_failure_and_completed_job_never_stop_others(self):
        with (TemporaryDirectory() as d, patch.object(pilot, "OUT", Path(d)),
              patch.object(pilot, "prepare", side_effect=[ValueError("audio"), 0]),
              patch.object(pilot, "stage"), patch.object(pilot, "report"),
              patch.object(pilot, "priority") as pause):
            with self.assertRaisesRegex(ValueError, "audio"):
                pilot.worker()
            pilot.worker()
            pause.assert_not_called()

    def test_preempt_only_known_sessions_and_hold_locks(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            flag = root / "priority.requested"
            flag.touch()
            with (patch.multiple(pilot.sweep, OUT=root, GATE=root/"gate.lock"),
                  patch.object(pilot, "CONTROLS", root/"controls"),
                  patch("diffa_ifeval_active_2k.stop_session") as stop):
                with pilot.priority():
                    self.assertEqual([c.args[0] for c in stop.call_args_list],
                                     [root/"controls", root, pilot.sweep.overnight.queue_folder("diffa", "active", 2)])
                    for p in [root/"gate.lock", root/"controls/start.lock", root/"start.lock", root/"worker.lock"]:
                        with self.assertRaises(BlockingIOError), lock(p):
                            pass
                self.assertTrue(flag.exists())

    def test_partial_control_uses_only_matching_ids_and_writes_no_scores(self):
        with TemporaryDirectory() as d:
            folder = Path(d)
            write_json(folder/"protocol.json", {})
            rec = dict(question_id="first")
            path = folder/"answers/a.json"
            write_json(path, dict(record=rec, protocol=digest(folder/"protocol.json"), response="x"))
            archive = {"a": dict(strict_prompt=False), "b": dict(strict_prompt=True)}
            happy = {"a": dict(metrics=dict(strict_prompt=True))}
            with (patch.object(control.ifbench, "score", return_value=[dict(strict_prompt=False)]),
                  redirect_stdout(io.StringIO()) as output):
                control.partial_counts(folder, {"a": rec, "b": {}}, {}, archive, happy)
            self.assertIn("1 matched: neutral 0, happy −2 1, random 0", output.getvalue())
            self.assertFalse((folder/"scores.jsonl").exists())
            write_json(path, dict(record=rec, protocol="wrong", response="x"))
            with self.assertRaises(ValueError):
                control.partial_counts(folder, {"a": rec}, {}, archive, happy)
