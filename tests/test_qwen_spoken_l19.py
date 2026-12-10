import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

import qwen_spoken_l19 as runner
from v2.utils import digest, write_json


class QwenL19Tests(unittest.TestCase):
    def test_reuse_and_negative_fit_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            spec = dict(fit=['fit'], test=['test'], orders=[''], previous='old', budget=1024)
            write_json(root / 'ifeval/protocol.json', spec)
            records = {(q, '', s): dict(question_id=q, order='', style=s, prompt='listen', clip=q+s)
                       for q in ('fit', 'test') for s in runner.STYLES}
            hashes = {runner.row_id(row): 'audio' for row in records.values()}
            model = SimpleNamespace(thinker=SimpleNamespace(model=SimpleNamespace(layers=[None]*20),
                                    config=SimpleNamespace(text_config=SimpleNamespace(hidden_size=1))))
            processor = Mock()
            hook = Mock(return_value=nullcontext())
            with (patch.object(runner, 'OUT', root), patch.object(runner, 'gpu', return_value=nullcontext()),
                  patch.object(runner, 'prepare', return_value=(spec, records, hashes)),
                  patch.object(runner, 'clip_path', side_effect=lambda src, key: root/(key+'.wav')),
                  patch.object(runner, 'read', wraps=runner.read), patch.object(runner, 'audio_mask'),
                  patch.object(runner.previous, 'saved', return_value={'response': 'archived Qwen'}),
                  patch.object(runner.qwen, 'load_model', return_value=(model, processor)) as load,
                  patch.object(runner.qwen, 'prepare_inputs', side_effect=lambda m,p,path,text:path.stem),
                  patch.object(runner, 'capture', side_effect=lambda m,p,x,layers,budget:
                               ('', {'audio': torch.tensor([[1. if x == 'fitneutral' else 3.]])})) as capture,
                  patch.object(runner, 'edit', hook),
                  patch.object(runner.qwen, 'generate_prepared', return_value=('fresh Qwen', 2)) as gen):
                for row in records.values():
                    write_json(root/(row['clip']+'.json'), dict(audio_sha256='audio'))
                runner.generate('ifeval')
                runner.generate('ifeval')
            self.assertEqual(load.call_count, 1)
            self.assertEqual(capture.call_count, 4)
            self.assertEqual(gen.call_count, 3)
            for call in hook.call_args_list:
                self.assertEqual(call.args[1], 'audio')
                self.assertEqual(call.args[2].item(), 2.)
                self.assertEqual(call.kwargs['strength'], -1)
            row = records['test', '', 'neutral']
            for s in runner.STYLES:
                value = runner.answer(root/'ifeval', digest(root/'ifeval/protocol.json'), row, s)
                self.assertEqual(value, 'archived Qwen' if s in ('neutral', 'terrified') else 'fresh Qwen')
