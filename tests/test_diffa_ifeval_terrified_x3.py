import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import diffa_ifeval_terrified_x3 as trial
import diffa_ifeval_terrified_strength as pilot
from v2.utils import lock


class PriorityTests(unittest.TestCase):
    def exercise(self, root, stopped, *, fail=False):
        gate = root / "pilot" / "worker.lock"
        events = []
        def while_gated(label):
            with self.assertRaises(BlockingIOError), lock(gate):
                pass
            events.append(label)
        def steer(run, plan, *, vector, strength):
            self.assertEqual((vector, strength), (trial.VECTOR, 3))
            while_gated("x3")
            if fail:
                raise RuntimeError("interrupted")
        with (patch.object(trial, "OUT", root / "trial"), patch.object(trial, "RUN", root),
              patch.object(pilot, "OUT", gate.parent), patch.object(trial, "arm", return_value=root/"x3"),
              patch.object(trial, "controls", return_value=({}, {"q": {}}, {})),
              patch.object(trial, "stop_session", return_value=stopped) as stop,
              patch.object(trial.queue, "start", side_effect=lambda *a: while_gated("rearm")) as start,
              patch.object(trial, "generate", side_effect=steer),
              patch.object(trial.queue, "score_direction") as score, patch.object(trial, "summary")):
            if fail:
                with self.assertRaisesRegex(RuntimeError, "interrupted"):
                    trial.run()
            else:
                trial.run()
            if (root/"x3/answers/q.json").exists():
                stop.assert_not_called()
                start.assert_not_called()
            else:
                self.assertEqual(stop.call_args.args[1][-3:], ["--active-block", "--strength", "2"])
                self.assertEqual(events, ["rearm", "x3"] if stopped else ["x3"])
                if stopped:
                    start.assert_called_once_with("diffa", "active", 2)
            if not fail:
                score.assert_called_once_with("ifeval", "terrified", "active", strength=3)
        with lock(gate):
            pass

    def test_rearms_only_the_active_queue_and_releases_gate_on_error(self):
        for stopped, fail in ((True, False), (True, True), (False, False)):
            with self.subTest(stopped=stopped, fail=fail), tempfile.TemporaryDirectory() as tmp:
                self.exercise(Path(tmp), stopped, fail=fail)

    def test_completed_run_can_score_without_interrupting_x2(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            answers = root/"x3/answers"
            answers.mkdir(parents=True)
            (answers/"q.json").touch()
            self.exercise(root, True)
