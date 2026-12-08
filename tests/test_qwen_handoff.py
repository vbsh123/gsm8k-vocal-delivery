from contextlib import nullcontext, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import kimi_ifeval_aligned_fit as aligned
from run_queues import qwen_after_kimi as queue
from v2.utils import write_json


class HandoffTests(unittest.TestCase):
    def test_live_scores_match_questions_and_do_not_select(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_json(root / "plan.json", {"bank": {}})
            controls = {(q, s): dict(response=s, metrics=dict(strict_prompt=i, loose_prompt=i))
                        for q in ("a", "b") for s, i in (("neutral", False), ("angry", True))}
            for index, arm in enumerate(aligned.development_arms((14,))):
                name = aligned.arm_name(arm)
                for q in ("a", "b") if index == 0 else ("a",):
                    write_json(root / "dev" / name / f"{q}.json",
                               dict(q=q, arm=name, response="neutral" if index == 0 else "edited"))
            out = StringIO()
            with patch.object(aligned, "prepare", return_value=({"dev": ["a", "b"]}, controls)), \
                    patch.object(aligned.ifeval, "score", return_value=[dict(strict_prompt=True, loose_prompt=True)]) as scorer, \
                    redirect_stdout(out):
                aligned.live_scores(root, root, (14,))
            self.assertIn("1/2 common questions", out.getvalue())
            self.assertIn("natural angry: 1 / 1", out.getvalue())
            self.assertEqual(scorer.call_args.args[-1], [dict(question_id="a", response="edited")])
            self.assertFalse((root / "winner.json").exists())
            self.assertFalse((root / "dev-scores.json").exists())

    def test_download_reservation_excludes_complete_shards(self):
        with TemporaryDirectory() as tmp, patch.object(queue, "SHARDS", (17, 19)):
            hub = Path(tmp)
            shard = hub / "models--Qwen--Qwen2.5-Omni-7B/snapshots" / queue.qwen.REVISION / "model-00001-of-00005.safetensors"
            shard.parent.mkdir(parents=True)
            shard.write_bytes(bytes(17))
            self.assertEqual(queue.disk_target(hub, True), 19 + 2 * queue.GIB)
            self.assertEqual(queue.disk_target(hub, False), 19 + 13 * queue.GIB)

    def test_handoff_waits_for_final_scoring_even_if_worker_exited(self):
        with TemporaryDirectory() as tmp, patch.object(queue, "KIMI", Path(tmp)):
            scores = Path(tmp) / "test-scores.json"
            def finish(_):
                write_json(scores, {str(i): {"strict_prompt": {"pairs": 254}} for i in range(4)})
            with patch.object(queue.time, "sleep", side_effect=finish) as sleep:
                queue.wait_for_kimi()
            sleep.assert_called_once()

    def test_release_only_after_scores_and_stop_once_enough(self):
        events = []
        available = Mock(free=11 * queue.GIB)
        def reclaim(repo, needed):
            events.append(repo)
            available.free = needed
        with patch.object(queue, "ROOT", Path("/workspace/gsm8k-vocal-delivery")), \
                patch.object(queue.subprocess, "run", side_effect=lambda *a, **k: events.append("check")), \
                patch.object(queue, "wait_for_kimi", side_effect=lambda: events.append("scores")), \
                patch.object(queue, "gpu", return_value=nullcontext()), \
                patch.object(queue, "env_ready", return_value=None), \
                patch.object(queue.shutil, "disk_usage", return_value=available), \
                patch.object(queue, "reclaim_weights", side_effect=reclaim), \
                patch.object(queue, "launch", side_effect=lambda *a: events.append(a)):
            queue.release_then_start(False)
        self.assertEqual(events, ["check", "scores", "moonshotai/Kimi-Audio-7B-Instruct", ("worker", False)])

    def test_failed_input_check_leaves_weights_and_queue_untouched(self):
        with patch.object(queue, "ROOT", Path("/workspace/gsm8k-vocal-delivery")), \
                patch.object(queue.subprocess, "run", side_effect=FileNotFoundError), \
                patch.object(queue, "reclaim_weights") as reclaim, patch.object(queue, "launch") as launch:
            with self.assertRaises(FileNotFoundError):
                queue.release_then_start(False)
            reclaim.assert_not_called()
            launch.assert_not_called()
