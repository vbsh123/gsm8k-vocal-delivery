from contextlib import ExitStack, contextmanager, nullcontext, redirect_stdout
from io import StringIO
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

import diffa_style_probe_matched_gap as run
from v2.utils import digest, write_json


class MatchedGapTests(unittest.TestCase):
    def test_matched_strengths_paired_summary_and_resume(self):
        strengths = []

        class FakeDiffa:
            checkpoint = "test"

            def __init__(self, budget, group):
                assert (budget, group) == (512, "semantic")

            @contextmanager
            def steer(self, layer, vec, strength):
                assert layer == 0
                strengths.append((vec * strength).tolist())
                yield

            def generate(self, audio, prompt):
                return {"response": audio.stem}

        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            root = Path(tmp)
            prior = run.fixed
            stack.enter_context(patch.object(prior, "OUT", root / "fixed"))
            stack.enter_context(patch.object(prior.pilot.probe, "OUT", root))
            stack.enter_context(patch.object(run, "OUT", prior.OUT / "matched-gap"))
            stack.enter_context(patch.object(prior, "LIMIT", 1))
            settings = dict(scale=2, layer=0, method="paired-ridge", group="semantic",
                            checkpoint="test", budget=512, prompt="math")
            write_json(root / "question-scores.json", dict(styles=["angry", *prior.STYLES],
                       scores={"L0-paired-ridge":{"q":[5, -1, 4, 2, 1]}}))
            write_json(prior.OUT / "cohort.json", {s:["q"] for s in prior.STYLES})
            write_json(prior.OUT / "settings.json", settings)
            recordings = {}
            for style in prior.STYLES:
                path = root / "audio" / "multiarith" / f"q-{style}.wav"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(style.encode())
                recordings[style] = [path.name, digest(path)]
                write_json(prior.OUT / "results" / f"q-{style}.json",
                           dict(question_id="q", style=style, metrics={prior.METRIC:style=="sad"}))
            stack.enter_context(patch.object(prior, "prepare", return_value=(
                {}, settings, {}, torch.tensor([2., 0.]), {"q":recordings})))
            stack.enter_context(patch.object(run, "Diffa", FakeDiffa))
            stack.enter_context(patch.object(run, "gpu", nullcontext))
            stack.enter_context(patch.object(run.multiarith, "score", side_effect=lambda cache, bank, rows:
                                [{prior.METRIC:rows[0]["response"]=="q-neutral"}]))
            with redirect_stdout(StringIO()) as out:
                run.run()
                run.run()
            self.assertEqual(strengths, [[6.,0.], [1.,0.], [3.,0.], [4.,0.]])
            self.assertIn("all N=4: fixed 1, matched-gap 1, newly rescued 1, fixed rescues lost 1.", out.getvalue())
