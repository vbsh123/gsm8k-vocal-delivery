import json
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import diffa_ifeval_then_missing_eval as chain
from v2.utils import digest, lock, write_json


class QueueOrderTests(unittest.TestCase):
    def test_partial_scores_require_each_question_style_pair(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(chain.heldout, "RUNS", Path(tmp)):
            task = Path(tmp) / "ifbench"
            write_json(task / "plan.json", {})
            path = task / "natural/scores.jsonl"
            path.parent.mkdir()
            rows = [dict(record=dict(question_id="q", style=s), metrics={"pass": False},
                         plan_sha256=digest(task / "plan.json")) for s in chain.heldout.STYLES]
            for subset, expected in ((rows[:2], False), ([rows[0], rows[1], rows[1]], False), (rows, True)):
                path.write_text("".join(json.dumps(r) + "\n" for r in subset))
                self.assertEqual(chain.scored("ifbench", ["q"]), expected)

    def test_prefix_and_eval_share_gate_before_standard_resumes(self):
        events = []
        with tempfile.TemporaryDirectory() as tmp:
            gate = Path(tmp) / "gate"

            @contextmanager
            def priority():
                with lock(gate):
                    events.append("gate entered")
                    yield
                    events.append("gate released")

            class Child:
                exitcode = 0

                def start(self):
                    with self_outer.assertRaises(BlockingIOError), lock(gate):
                        pass
                    events.append("prefix")

                def join(self):
                    pass

            self_outer = self
            def eval_start(log):
                with self.assertRaises(BlockingIOError), lock(gate):
                    pass
                events.append("eval")

            with (
                patch.object(chain.prefix, "controls"),
                patch.object(chain.prefix, "OUT", Path(tmp) / "prefix"),
                patch.object(chain.heldout, "RUNS", Path(tmp) / "heldout"),
                patch.object(chain.heldout, "pause"),
                patch.object(chain, "scored", side_effect=[False, False, True, True]),
                patch.object(chain, "global_priority", priority),
                patch.object(chain.multiprocessing, "get_context") as context,
                patch.object(chain.heldout, "start", side_effect=eval_start),
                patch.object(chain.standard, "start", side_effect=lambda model: events.append("standard")),
            ):
                context.return_value.Process.return_value = Child()
                chain.run()
            self.assertEqual(events, ["gate entered", "prefix", "eval", "standard", "gate released"])
