import gzip
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

import qwen_ifeval_selected as follow
from qwen_ifeval_layer_sweep import edit


class DecoderBlock(torch.nn.Module):
    def forward(self, hidden):
        return (hidden, None)


class SelectedLayerTests(unittest.TestCase):
    def test_full_split_keeps_every_screen_question_out_of_test(self):
        with gzip.open(follow.natural.REFERENCE, 'rt') as f:
            bank = json.load(f)['ifeval']['bank']
        original = random.Random(42).sample(sorted(bank), 200)
        fit, screen = follow.sweep.split(original)
        full_fit, full_test = follow.split(bank, dict(fit=fit, test=screen))
        self.assertEqual((len(full_fit), len(full_test)), (254, 254))
        self.assertTrue(set(original) <= set(full_fit))
        self.assertFalse(set(full_fit) & set(full_test))
        self.assertEqual(set(full_fit + full_test), set(bank))
        self.assertEqual(set(follow.ARMS.values()), {(g, i, s) for g, i in
                         [('answer', 4), ('audio', 9), ('audio', 15), ('audio', 18), ('audio', 19)]
                         for s in (-1, -1.5)})

    def test_strength_scales_only_the_selected_positions(self):
        layer = DecoderBlock()
        hidden = torch.zeros(1, 3, 2)
        mask = torch.tensor([[False, True, False]])
        vector = torch.tensor([2., 4.])
        for group in ('audio', 'answer'):
            with edit(layer, group, vector, mask, strength=-1.5):
                h, _ = layer(hidden)
                step, _ = layer(hidden[:, :1])
            expected = hidden.clone()
            expected[:, 1 if group == 'audio' else 2] = -1.5 * vector
            self.assertTrue(torch.equal(h, expected))
            self.assertTrue(torch.equal(step, hidden[:, :1] if group == 'audio' else expected[:, -1:]))

    def test_archived_and_new_deltas_share_layer_order_and_question_weight(self):
        from types import SimpleNamespace

        with TemporaryDirectory() as d:
            pilot_dir = Path(d) / 'pilot'
            source = Path(d) / 'natural'
            new = Path(d) / 'full'
            with patch.object(follow, 'OUT', new), patch.object(follow.sweep, 'OUT', pilot_dir), patch.object(follow.sweep, 'SOURCE', source):
                follow.write_json(pilot_dir / 'protocol.json', {})
                (source / 'natural').mkdir(parents=True)
                (source / 'natural/scores.jsonl').write_text('')
                indices = torch.arange(28.).view(28, 1)
                follow.save_tensor(pilot_dir / 'pairs/old.pt', dict(q='old', protocol=follow.digest(pilot_dir / 'protocol.json'),
                                   answer=indices, audio=indices + 100))
                layers = list(range(28))
                model = SimpleNamespace(thinker=SimpleNamespace(config=SimpleNamespace(text_config=SimpleNamespace(hidden_size=1))))

                def capture(model, proc, style, selected):
                    values = torch.tensor(selected).float().view(-1, 1)
                    scale = 3 if style == 'terrified' else 0
                    return '', {'answer': scale*values, 'audio': scale*(values+100)}

                with patch.object(follow.sweep, 'capture', side_effect=capture) as collect:
                    for _ in range(2):
                        result = follow.fit_vectors(model, None, layers, lambda q, s: s, {'fit': ['old']}, ['old', 'new'], 'full')
                        for (group, i), v in result.items():
                            self.assertEqual(v.item(), 2*(i + (100 if group == 'audio' else 0)))
                    self.assertEqual(collect.call_count, 2)

    def test_resume_requires_same_protocol_question_and_arm(self):
        with TemporaryDirectory() as d, patch.object(follow, 'OUT', Path(d)):
            arm = 'audio-L15-x-1.5'
            row = dict(protocol='full', arm=arm, q='q', response='answer')
            path = follow.answer_path(arm, 'q')
            self.assertIsNone(follow.saved(arm, 'q', 'full'))
            follow.write_json(path, row)
            self.assertEqual(follow.saved(arm, 'q', 'full'), row)
            for changed in [dict(protocol='pilot'), dict(q='other'), dict(arm='audio-L15-x-1')]:
                follow.write_json(path, dict(row, **changed))
                with self.assertRaises(ValueError):
                    follow.saved(arm, 'q', 'full')
