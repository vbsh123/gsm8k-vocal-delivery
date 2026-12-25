from contextlib import nullcontext
from itertools import permutations
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

import diffa_ifeval_pilots as pilot


class Pilots(unittest.TestCase):
    def test_vectors_and_coverage(self):
        jobs = list(pilot.trials())
        self.assertEqual(len({j.name for j in jobs}), 39)
        self.assertEqual(len(jobs), 39)
        a, b, _, _ = styles = pilot.mix.STYLES
        pairs = set(permutations(styles, 2))
        self.assertEqual({j.name for j in jobs if j.audio in styles},
                         {f'audio-{x}+{y}' for x, y in pairs})
        self.assertEqual({j.name for j in jobs if j.name.startswith('minus-')},
                         {f'minus-{x}+{y}' for x, y in pairs})
        self.assertEqual(len([j for j in jobs if j.name.startswith('half-')]), 6)
        self.assertEqual(len([j for j in jobs if not j.audio]), 9)
        vectors = {s: {'values': [i+1]*4096} for i, s in enumerate(styles)}
        lookup = {j.name: j.vector(vectors) for j in jobs}
        self.assertTrue((lookup[f'half-{a}+{b}'] == 1.5).all())
        self.assertTrue((lookup[f'minus-{a}+{b}'] == 1).all())
        self.assertTrue((lookup[f'audio-{a}+{b}'] == 2).all())
        self.assertTrue((lookup['text-'+b] == -2).all())
        self.assertIsNone(lookup['text'])

    def test_text_only(self):
        chat = Mock(return_value='wrapped')
        generate = Mock(return_value=(torch.tensor([[1, 2, 3]]), 1))
        model = Mock(budget=1024)
        model.tokenizer.return_value.input_ids = torch.tensor([[1, 2]])
        model.model.llm_model.get_input_embeddings.return_value = torch.nn.Embedding(5, 4)
        model.tokenizer.batch_decode.return_value = ['xyz']
        model.tokenizer.encode.return_value = [3]
        modules = {'src.dataloader': SimpleNamespace(build_chat_prompt=chat),
                   'src.fast_dllm.diffa_generate': SimpleNamespace(generate=generate)}
        with patch.dict('sys.modules', modules):
            result = pilot.text_only(model, 'original')
        self.assertEqual(chat.call_args.args[0][-1], {'role': 'user', 'content': 'original'})
        self.assertEqual(generate.call_args.kwargs['speech_embeds'].shape, (1, 0, 4))
        self.assertEqual(result['response'], 'xyz')
        self.assertEqual(model.tokenizer.batch_decode.call_args.args[0].tolist(), [[3]])
        model.generate.assert_not_called()

    def test_reuses_signed_answers_and_resumes(self):
        trial = next(t for t in pilot.trials() if t.name == 'minus-angry+happy')
        rows = [dict(question_id=q, prompt=q, order='', style='neutral') for q in ('q3', 'q1')]
        metrics = [dict(strict_prompt=x) for x in (True, False)]
        data = dict(rows=rows, vectors={s: dict(values=[i+1]*4096) for i,s in enumerate(pilot.mix.STYLES)},
                    controls={s: metrics for s in trial.controls})
        backend = Mock()
        backend.steer.side_effect = lambda *_: nullcontext()
        backend.generate.return_value = {'response': 'new'}
        with TemporaryDirectory() as tmp, patch.object(pilot, 'OUT', Path(tmp)/'pilot'), \
                patch.object(pilot, 'OLD', Path(tmp)), patch.object(pilot, 'score', return_value=metrics) as score:
            old = 'compose/ifeval/happy-angry'
            pilot.write_json(Path(tmp)/old/'answers/003.json',
                             dict(arm=old, record=rows[0], protocol='old', response='prior'))
            for _ in range(2):
                pilot.run_trial(trial, backend, {'neutral': 'clip'}, data, [2,0], 'old', 'new')
            score.assert_called_once_with(data, ['prior', 'new'])
            backend.generate.assert_called_once_with('clip', 'q1')
            with self.assertRaisesRegex(ValueError, 'Wrong pilot results'):
                pilot.run_trial(trial, backend, {}, data, [2,0], 'old', 'wrong')

    def test_worker_filter(self):
        with TemporaryDirectory() as tmp, patch.object(pilot, 'PORT', Path(tmp)/'checkout'), \
                patch.object(pilot, 'OLD', Path(tmp)/'archive'):
            proc = Path(tmp)/'proc'
            (proc/'fd').mkdir(parents=True)
            (proc/'cwd').symlink_to(pilot.PORT)
            cmd = b'python\0-u\0diffa_mix.py\0run\0compose\x001/1\0'
            (proc/'cmdline').write_bytes(cmd)
            self.assertFalse(pilot.old_worker(proc))
            (proc/'fd/8').symlink_to(pilot.OLD/'worker.lock')
            self.assertTrue(pilot.old_worker(proc))
            (proc/'cmdline').write_bytes(cmd.replace(b'compose', b'transfer'))
            self.assertFalse(pilot.old_worker(proc))

    def test_full_coverage(self):
        jobs = list(pilot.full_trials())
        self.assertEqual(len(jobs), 34)
        self.assertEqual(len({t.name for t in jobs}), 34)
        self.assertEqual(set(jobs[:30]), {t for t in pilot.trials() if t.audio})
        self.assertTrue(all(t.name.startswith('minus-') for t in jobs[:12]))
        self.assertEqual({(t.audio, t.terms) for t in jobs[30:]},
                         {(s, ((s, 1),)) for s in pilot.mix.STYLES})

    def test_full_reindexes_by_test_index_and_scores_outside_pilot(self):
        t = next(t for t in pilot.full_trials() if t.name == 'audio-angry+happy')
        rows = [dict(question_id=q, order='', prompt=q, style='neutral') for q in ('a','b','c')]
        metrics = [dict(strict_prompt=x) for x in (True, False, True)]
        data = dict(rows=rows, vectors={'happy':dict(values=[1]*4096)},
                    controls={k: metrics for k in (*t.controls, *('+'+s for s in pilot.mix.STYLES))})
        model = Mock()
        model.steer.side_effect = lambda *_: nullcontext()
        model.generate.return_value = {'response': 'new'}
        with TemporaryDirectory() as tmp, patch.object(pilot, 'OLD', Path(tmp)), \
                patch.object(pilot, 'OUT', Path(tmp)/'pilot'), patch.object(pilot, 'FULL', Path(tmp)/'full'), \
                patch.object(pilot, 'score', return_value=metrics) as score:
            src = pilot.OUT/t.name/'answers/001.json'
            row = dict(rows[2], style='angry', clip=pilot.WAV_HASHES['angry'])
            pilot.write_json(src, dict(arm=t.name, record=row, response='pilot', protocol='p'))
            for _ in range(2):
                pilot.run_trial(t, model, {'angry':'a.wav'}, data, [0,1,2], 'old', 'full', ('p',{2:1},{t.name}))
            score.assert_called_once_with(data, ['new', 'new', 'pilot'])
            self.assertEqual(model.generate.call_count, 2)
            import json
            result = json.loads((pilot.FULL/t.name/'paired-summary.json').read_text())
            self.assertEqual(result['outside_pilot']['neutral'][0]['n'], 2)
            self.assertEqual(result['comparisons']['neutral'][0]['n'], 3)
