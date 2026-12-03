from contextlib import contextmanager, nullcontext
from hashlib import sha256
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import torch
import diffa_style_probe_overnight as run


class OvernightTests(unittest.TestCase):
    def test_portable_zip_and_source_hash(self):
        p = run.probe
        data = b"fixture"
        member = "outputs/old/clip.wav"
        plan = dict(tasks={"ifeval":{"q":{"angry":[member,sha256(data).hexdigest()]}}})
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            archive = root / "diffa-style-probe-inputs.zip"
            with ZipFile(archive,"w") as z:
                z.writestr(member,data)
            with patch.object(p,"ROOT",root/"repo"), patch.object(p,"OUT",root/"out"):
                p.prepare(plan)
                self.assertEqual((p.OUT/"audio/ifeval/q-angry.wav").read_bytes(),data)

    def test_layer_and_scale_come_from_source(self):
        x = torch.randn(40,5,4,20,generator=torch.Generator().manual_seed(2))
        x[:,0,2,0] += 10
        with tempfile.TemporaryDirectory() as t, patch.object(run, "OUT", Path(t)):
            spec, vec = run.freeze_intervention(dict(checkpoint={}),list(range(40)),x,run.probe.fit_axes(x))
            self.assertEqual(spec["layer"], run.probe.LAYERS[2])
            self.assertEqual(spec["strengths"]["angry"], -1)
            self.assertAlmostEqual(float(vec.norm()), spec["scale"], places=4)

    def test_generations_and_resume(self):
        from v2.utils import write_json
        calls = []
        class Model:
            checkpoint = {}
            def __init__(self,*args,**kwargs): self.sign = 0
            @contextmanager
            def steer(self, layer, vec, sign):
                self.sign = sign
                try: yield
                finally: self.sign = 0
            def generate(self, audio, prompt):
                calls.append(self.sign)
                return {"response":"#### 2"}
        def score(q,s,bank,texts):
            self.assertEqual(set(texts),{"unsteered","intervention"})
            write_json(run.OUT/"scores"/f"{q}-{s}.json",{})
        spec=dict(layer=0,prompt="task",strengths={s:-1 if s=="angry" else 1 for s in run.STYLES})
        with tempfile.TemporaryDirectory() as t, patch.object(run,"OUT",Path(t)), \
                patch.object(run,"Diffa",Model),patch.object(run,"gpu",nullcontext),patch.object(run,"score_case",score):
            for _ in range(2):
                run.steer(dict(checkpoint={}), {"q":{}}, spec, torch.ones(2))
            self.assertEqual(calls,[0,1]*4+[0,-1])
