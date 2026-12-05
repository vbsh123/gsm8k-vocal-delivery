from types import SimpleNamespace
import unittest

from v2.kimi import audio_before_task


class AudioFirstTests(unittest.TestCase):
    def test_complete_marked_block_moves_with_masks_and_retains_control_tokens(self):
        tokens = SimpleNamespace(
            kimia_user_msg_start=10,
            kimia_text_blank=0,
            media_begin=11,
            media_end=12,
            kimia_speech_ct_id=13,
            msg_end=14,
            kimia_assistant_msg_start=15,
        )
        ids = [101, 102]
        features = [object()]
        history = SimpleNamespace(
            audio_token_ids=[10, 0, 0, 11, 71, 72, 12, 13, 14, 15],
            text_token_ids=[0, *ids, 0, 0, 0, 0, 0, 0, 0],
            is_continuous_mask=[0, 0, 0, 0, 1, 1, 0, 0, 0, 0],
            audio_token_loss_mask=list(range(10)),
            text_token_loss_mask=list(range(10, 20)),
            continuous_feature=features,
            is_valid=lambda: True,
        )
        with self.assertRaises(ValueError):
            audio_before_task(history, [999], tokens)
        audio_before_task(history, ids, tokens)
        self.assertEqual(
            history.audio_token_ids, [10, 11, 71, 72, 12, 0, 0, 13, 14, 15]
        )
        self.assertEqual(history.text_token_ids, [0, 0, 0, 0, 0, *ids, 0, 0, 0])
        self.assertEqual(history.is_continuous_mask, [0, 0, 1, 1, 0, 0, 0, 0, 0, 0])
        order = [0, 3, 4, 5, 6, 1, 2, 7, 8, 9]
        self.assertEqual(history.audio_token_loss_mask, order)
        self.assertEqual(history.text_token_loss_mask, [i + 10 for i in order])
        self.assertIs(history.continuous_feature, features)
