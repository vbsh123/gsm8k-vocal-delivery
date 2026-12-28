from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import kimi_ifeval_replay as replay
from v2.utils import digest, write_json


def metric(value):
    return {
        f"{mode}_{unit}": score
        for mode in ("strict", "loose")
        for unit, score in (("prompt", value), ("instructions", [value]))
    }


class ReplayTest(unittest.TestCase):
    def test_distinguishes_response_changes_from_scoring_changes(self):
        result = replay.compare(
            {"a": "old", "b": "same"},
            {"b": "same", "a": "new"},
            {"a": metric(True), "b": metric(False)},
            {"b": metric(True), "a": metric(False)},
        )
        self.assertEqual(result["changed_text"], ["a"])
        self.assertEqual(result["same_text_changed_scores"], ["b"])
        self.assertEqual(result["metrics"]["strict_prompt"]["changed"], ["a", "b"])
        with self.assertRaises(ValueError):
            replay.compare({"q": "text"}, {"z": "text"}, {}, {})

    def test_regenerates_even_with_refit_answers_then_resumes_only_replay(self):
        with TemporaryDirectory() as temp, redirect_stdout(StringIO()):
            root = Path(temp)
            records = [("q", "", {"record": {"question_id": "q"}}, "key")]
            raw = dict(key="key", arm="neutral", response="old", protocol="source")
            saved = root / "source/answers/neutral/key.json"
            write_json(saved, raw)
            model = Mock(settings={}, layers=list(replay.sweep.LAYERS))
            model.generate.return_value = {"response": "fresh"}
            spec = dict(model={}, test=["q"])
            write_json(root / "protocol.json", dict(source="source"))
            write_json(root / "ifeval/plan.json", dict(bank={}))
            for s in replay.refit.STYLES:
                path = root / "source" / "L22-x1" / s
                write_json(path / "protocol.json", dict(protocol="source"))
                write_json(
                    path / "paired.json",
                    dict(
                        protocol=digest(path / "protocol.json"),
                        scores={"": {"q": {"neutral": metric(False)}}},
                    ),
                )
            with (
                patch.object(replay, "OUT", root),
                patch.object(replay.refit, "OUT", root / "source"),
                patch.object(replay.spoken, "RUNS", root),
                patch.object(
                    replay,
                    "prepare",
                    return_value=(spec, records, {"q": "old"}, digest(root / "protocol.json")),
                ),
                patch.object(replay.old, "checked_input", return_value=("verified.wav", "prompt")),
                patch.object(replay.sweep.fit, "Kimi", return_value=model) as load,
                patch.object(
                    replay.sweep.fit.ifeval, "score", return_value=[metric(False), metric(True)]
                ) as score,
            ):
                with self.assertRaisesRegex(ValueError, "Incomplete"):
                    replay.score()
                replay.generate()
                replay.generate()
                load.assert_called_once_with(1024)
                model.generate.assert_called_once_with("verified.wav", "prompt")
                self.assertEqual(replay.read(saved), raw)
                replay.score()
                self.assertEqual([row["response"] for row in score.call_args.args[2]], ["old", "fresh"])
                result = replay.read(root / "comparison.json")
                self.assertEqual(result["changed_text"], ["q"])
                self.assertFalse(any(result["reference_score_changes"].values()))
                write_json(root / "answers/neutral/key.json", raw)
                with self.assertRaisesRegex(ValueError, "Incompatible"):
                    replay.generate()

    def test_reject_missing_control(self):
        with TemporaryDirectory() as temp, patch.object(replay.refit, "OUT", Path(temp)):
            write_json(Path(temp) / "protocol.json", {})
            records = [("q", "", {}, "missing")]
            with (
                patch.object(replay.refit, "prepare", return_value=({}, {}, "token")),
                patch.object(replay.old, "records", return_value=records),
                self.assertRaisesRegex(ValueError, "Missing refit control"),
            ):
                replay.prepare()
