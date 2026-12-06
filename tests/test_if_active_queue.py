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
