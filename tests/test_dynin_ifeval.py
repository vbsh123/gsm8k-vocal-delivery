import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import dynin_ifeval as dynin
import omni_ifeval as omni

try:
    import torch
except ImportError:
    torch = None


class JennyRun(unittest.TestCase):
    def test_default_is_all_spoken_and_reuses_omni_inputs(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ), \
                patch.object(dynin, 'OUT', Path(tmp)), patch.object(omni, 'OUT', omni.OUT), \
                patch.object(omni, 'stage_audio') as stage, patch.object(omni, 'check_audio'), \
                patch.object(dynin, 'run') as run, patch.object(sys, 'argv', ['runner', 'run']):
            original = omni.AUDIO
            with redirect_stdout(io.StringIO()):
                dynin.main()
            bank, hashes, ids, places = run.call_args.args
            self.assertEqual(places, ('spoken',))
            self.assertEqual(stage.call_args.args[-1], places)
            self.assertEqual(omni.AUDIO, original)
            self.assertNotEqual(omni.OUT, original.parent)
            jobs = list(omni.jobs(bank, ids, places))
            self.assertEqual(len(ids), 508)
            self.assertEqual(len({job[3] for job in jobs}), 2032)
            self.assertTrue(all(job[4] == omni.ifeval.INSTRUCTION for job in jobs))
            self.assertEqual(os.environ['HF_HUB_CACHE'], '/dev/shm/dynin/hub')

    @unittest.skipIf(torch is None, 'torch required')
    def test_speech_block_and_termination(self):
        class Tokenizer:
            def __len__(self):
                return 126372

            def __call__(self, text):
                return SimpleNamespace(input_ids=[101])

            def decode(self, ids, **kwargs):
                return str(ids)

        model = SimpleNamespace(device='cpu', config=SimpleNamespace(max_sequence_length=4096))
        with patch.object(dynin, 'decode', return_value=[7, 126348, 9]) as decode:
            result = dynin.generate(model, Tokenizer(), 'request', [0, 4095])
        self.assertEqual(decode.call_args.args[1].tolist(), [[126096, 126097, 134564, 138659, 126098, 101]])
        self.assertEqual(result['response'], '[7]')
        self.assertFalse(result['cutoff'])

    @unittest.skipIf(torch is None, 'torch required')
    def test_confident_slot_first_and_eos_only_after_complete_block(self):
        class Model:
            def __init__(self):
                self.head = torch.nn.Identity()
                self.calls = []

            def get_output_embeddings(self):
                return self.head

            def __call__(self, ids):
                self.calls.append(ids.tolist()[0])
                logits = torch.zeros(1, ids.size(1), 10)
                logits[0, 1, 3] = 2
                logits[0, 2, 4] = 5
                logits[0, 3:, 7] = 9
                return SimpleNamespace(logits=self.head(logits))

        model = Model()
        with patch.object(dynin, 'STOP', (4,)):
            self.assertEqual(dynin.decode(model, torch.tensor([[1]]), 4), [3, 4])
        self.assertEqual(len(model.calls), 2)
        self.assertEqual(model.calls[1], [1, dynin.MASK, 4, dynin.MASK, dynin.MASK])
        self.assertFalse(model.head._forward_pre_hooks)

    @unittest.skipUnless(torch is not None and os.getenv('DYNIN_REFERENCE_UNITS'),
                         'set DYNIN_REFERENCE_UNITS to reference EMOVA JSON for the staged Jenny WAVs')
    def test_against_reference_encoder(self):
        import dynin_emova
        weights = dynin_emova.weights()
        reference = json.loads(Path(os.environ['DYNIN_REFERENCE_UNITS']).read_text())
        self.assertTrue(reference)
        for clip, entry in reference.items():
            with self.subTest(clip=clip):
                self.assertEqual(omni.digest(omni.AUDIO/clip), entry['sha256'])
                self.assertEqual(dynin_emova.encode(weights, omni.AUDIO/clip), entry['units'])
