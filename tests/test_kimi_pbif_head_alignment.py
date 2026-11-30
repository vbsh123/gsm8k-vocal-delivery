import tempfile
import unittest
from contextlib import nullcontext, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import torch

import kimi_pbif_head_alignment as align


class AlignmentTest(unittest.TestCase):
    def test_cosine_of_the_mean_and_zero_shift(self):
        shifts = torch.tensor([[[1., 1.], [1., 0.]], [[3., -1.], [-1., 0.]]])
        metrics = align.geometry(shifts, torch.tensor([[1., 0.], [0., 1.]]))
        self.assertEqual(metrics[0]["cosine"], 1.)
        self.assertEqual(metrics[0]["shift_norm"], 2.)
        self.assertIsNone(metrics[1]["cosine"])

    def test_replay_resume_and_matched_orders(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            wav = root/"input.wav"
            wav.write_bytes(b"example")
            acts = torch.tensor([[1., 0.], [0., 1.]])
            ref = dict(test_ids=["q"], source_sha256="source")
            jobs = []
            for order in align.heads.ORDERS:
                for arm, delta in (("neutral", 0), ("whole-first-selected", 3), ("whole-first-random", -1)):
                    r = dict(response=arm, audio_file=str(wav), audio_sha256=align.digest(wav), delta=delta)
                    edit = None if not delta else ([], 1., True)
                    jobs.append((arm,"q",order,r,edit,"source"))
            bundle = ({}, {}, ref, {"test_ids":["q"]}, acts)
            def capture(model, layers, row, plan):
                return dict(forwards=3, response=row["response"], answer_means=acts*row["delta"])
            output = StringIO()
            with (patch.object(align, "OUT", root/"out"), patch.object(align,"inputs",return_value=bundle),
                  patch.object(align,"entries",return_value=jobs), patch.object(align.heads.fit,"gpu_queue",new=nullcontext),
                  patch.object(align.heads.fit.kimi,"load_model"), patch.object(align.heads.fit.kimi,"decoder_layers",return_value=list(range(28))),
                  patch.object(align.heads,"projections"), patch.object(align.heads.spoken,"long_audio_guard",return_value=nullcontext()),
                  patch.object(align.heads,"edit_heads",return_value=nullcontext()), patch.object(align.heads.fit,"capture",side_effect=capture) as hook,
                  redirect_stdout(output)):
                align.run("run")
                align.run("run")
                align.run("summary")
                self.assertEqual(hook.call_count, 6)
                self.assertIn("L27 cosine +1.000",output.getvalue())
                self.assertIn("L15 cosine -1.000",output.getvalue())
                jobs[-1][3]["response"] = "different from replay"
                output.seek(0); output.truncate()
                align.run("summary")
                self.assertIn("5/6", output.getvalue())
                self.assertNotIn("cosine",output.getvalue())
