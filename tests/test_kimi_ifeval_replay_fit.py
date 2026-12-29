from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch
import tarfile

import kimi_ifeval_replay_fit as replay
from v2.utils import write_json


class FitReplayTest(TestCase):
    def inputs(self):
        split = replay.read(replay.sweep.fit.SPLIT)
        ids = replay.sweep.fit.partition(split)
        spec = dict(fit=ids["fit"] + ids["dev"], test=ids["test"], budget=1024,
                    seed=42, orders=[""], model=dict(decoding=dict(max_new_tokens=1024)))
        clips = replay.sweep.archived(replay.sweep.AUDIO_SOURCE)["ifeval"]["clips"]
        inputs = {(q, o, s): dict(record=dict(question_id=q, order=o, style=s,
                                              prompt=replay.ifeval.INSTRUCTION), audio_sha256=sha)
                  for q, o, s, sha, _ in clips if s == "neutral"}
        return spec, list(replay.old.records(spec, inputs, "fit")), split

    def test_original_fit_and_all_historical_wavs(self):
        spec, items, split = self.inputs()
        replay.validate(spec, items, split)
        self.assertEqual(len(items), 254)
        self.assertFalse(set(spec["test"]) & {i[0] for i in items})
        for field in ("audio_sha256", "prompt", "style", "order"):
            target = items[0][2] if field == "audio_sha256" else items[0][2]["record"]
            with patch.dict(target, {field: "wrong"}), self.assertRaises(ValueError):
                replay.validate(spec, items, split)

    def test_reject_test_overlap_and_changed_order(self):
        spec, items, split = self.inputs()
        with patch.dict(spec["model"], input_order="audio-first"), self.assertRaises(ValueError):
            replay.validate(spec, items, split)
        spec["test"][0] = spec["fit"][0]
        with self.assertRaises(ValueError):
            replay.validate(spec, items, split)

    def test_fresh_resume_and_score(self):
        spec, items, _ = self.inputs()
        model = Mock(settings=spec["model"], layers=range(28), audio_first=False)
        model.generate.return_value = dict(response="answer", response_tokens=1)
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            root = Path(tmp)/"repo"
            out = root/"outputs/replay"
            write_json(root/"ifeval/plan.json", dict(bank={}))
            write_json(out/"protocol.json", dict(ids=spec["fit"]))
            write_json(out/"environment.json", {})
            stamp = replay.digest(out/"protocol.json")
            with (patch.object(replay, "ROOT", root), patch.object(replay, "OUT", out),
                  patch.object(replay.spoken, "RUNS", root),
                  patch.object(replay, "prepare", return_value=(spec, items, stamp)),
                  patch.object(replay.sweep.fit, "Kimi", return_value=model) as load,
                  patch.object(replay.old, "checked_input", return_value=("clip","text")),
                  patch.object(replay.ifeval, "score", return_value=[
                      dict(strict_prompt=True, loose_prompt=True, strict_instructions=[True],
                           loose_instructions=[True]) for _ in items])):
                with self.assertRaises(ValueError):
                    replay.score()
                replay.generate()
                replay.generate()
                self.assertEqual(model.generate.call_count,254)
                load.assert_called_once_with(1024)
                replay.score()
                replay.summary()
                with tarfile.open(root.parent/"kimi-neutral-fit254.tar.gz") as z:
                    self.assertEqual(len(z.getnames()),257)
                self.assertEqual(set(replay.read(out/"comparison.json")["scores"]),set(spec["fit"]))
                with self.assertRaises(ValueError):
                    replay.cached(items[0][0], items[0][-1], "stale")
