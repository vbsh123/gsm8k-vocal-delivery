import hashlib
import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import kimi_ifeval_1k_layers_x2 as pilot
from v2.utils import digest, write_json


class LayerPilotTests(unittest.TestCase):
    def test_scope_and_controls(self):
        controls = pilot.archived(pilot.ARCHIVE)
        splits = pilot.aligned.partition(pilot.aligned.read(pilot.aligned.SPLIT))
        self.assertEqual(controls["strict_passes"], dict(neutral=135, angry=174, happy=142, sad=156, terrified=165))
        self.assertEqual(set(controls["dev"]), set(splits["dev"]))
        self.assertTrue(set(splits["fit"]).isdisjoint(controls["dev"]))
        self.assertEqual((pilot.BUDGET, pilot.STRENGTH, pilot.LAYERS), (1024, 2, tuple(range(28))))
        self.assertEqual(sum(x["neutral"][0] for x in controls["dev"].values()), 14)
        self.assertEqual(sum(x["angry"][0] for x in controls["dev"].values()), 26)

    def test_live_summary_requires_every_layer_on_the_same_prompt(self):
        ids = pilot.aligned.partition(pilot.aligned.read(pilot.aligned.SPLIT))["dev"]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_json(root / "protocol.json", dict(dev=ids, archive=digest(pilot.ARCHIVE), target="angry"))
            controls = pilot.archived(pilot.ARCHIVE)["dev"]
            q = ids[0]
            write_json(root / "replay" / f"{q}.json", dict(q=q, sha256=controls[q]["neutral"][2]))
            for layer in (0, 1):
                for q in ids[:2-layer]:
                    write_json(root / "answers" / f"L{layer:02}" / f"{q}.json",
                               dict(q=q, layer=layer, response="edited"))
            log = io.StringIO()
            with (patch.object(pilot, "LAYERS", (0, 1)), redirect_stdout(log),
                  patch.object(pilot.ifeval, "score", return_value=[dict(strict_prompt=True, loose_prompt=True)]) as score):
                pilot.summary(root, root)
            self.assertIn("3/128 edited answers; 1/64 prompts", log.getvalue())
            self.assertIn("L00", log.getvalue())
            self.assertIn("L01", log.getvalue())
            score.assert_called_once()

            # A different replay can change the pass/fail baseline for every layer.
            changed = "live neutral"
            write_json(root / "replay" / f"{q}.json",
                       dict(q=q, response=changed, sha256=hashlib.sha256(changed.encode()).hexdigest()))
            new_pass = not controls[q]["neutral"][0]
            log = io.StringIO()
            with (patch.object(pilot, "LAYERS", (0, 1)), redirect_stdout(log),
                  patch.object(pilot.ifeval, "score", side_effect=[
                      [dict(strict_prompt=new_pass, loose_prompt=new_pass)],
                      [dict(strict_prompt=new_pass, loose_prompt=new_pass)],
                  ]) as score):
                pilot.summary(root, root)
            self.assertEqual(score.call_args_list[0].args[2], [dict(question_id=q, response=changed)])
            self.assertIn("1 replay texts differ", log.getvalue())
            self.assertRegex(log.getvalue(), r"L00\s+\d+\s+\d+\s+0 / 0\s+\+0\.00")
