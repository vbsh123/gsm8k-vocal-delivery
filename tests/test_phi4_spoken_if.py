import gzip
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import torch

import phi4_spoken_if as run
from bbh_candidate_adapters import phi_prompt


class PhiSpokenTests(unittest.TestCase):
    def test_native_and_aligned_templates(self):
        self.assertEqual(phi_prompt(run.INSTRUCTION), run.NATIVE)
        processor = Mock()
        wrapped = run.AlignedProcessor(processor)
        wrapped(text=run.NATIVE, audios=['original'])
        processor.assert_called_once_with(
            text='<|user|>This is the audio: <|audio_1|>. Follow the instructions in the audio.<|end|><|assistant|>',
            audios=['original'])
        with self.assertRaises(ValueError):
            wrapped(text='other')
        with patch.object(run, 'DIFFA_WORDING', True):
            self.assertIn('--diffa-wording', run.command('py', 'worker', 'ifeval'))

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        p = patch.multiple(run, OUT=self.root/'out', RUNS=self.root/'inputs', MANIFEST=self.root/'manifest.gz')
        p.start()
        self.addCleanup(p.stop)

    def test_canonical_partitions_and_manifest(self):
        # Also check the real MathIF repeated-question partition and both PBIF orders.
        original = run.ROOT / 'data/kimi-spoken-if-source.json.gz'
        run.MANIFEST.write_bytes(original.read_bytes())
        with gzip.open(original, 'rt') as stream:
            refs = json.load(stream)
        for task, size in run.SIZES.items():
            src = run.RUNS / task
            ref = refs[task]
            records = [dict(question_id=q, order=o, style=s, clip=f'{q}-{o}-{s}', prompt=run.INSTRUCTION)
                       for q,o,s,h,_ in ref['clips'] if s in run.NATURAL]
            requests = {r['clip']: dict(style=r['style']) for r in records}
            plan = dict(benchmark=task, placement='spoken', voice='en-US-JennyNeural',
                        bank=ref['bank'], records=records, requests=requests)
            run.write_json(src/'plan.json', plan)
            spec, mapping, _ = run.prepare(task)
            self.assertEqual(len(mapping), size * (4 if task=='pbif' else 2))
            self.assertFalse(set(spec['fit']) & set(spec['test']))
            self.assertEqual(len(spec['test']), size//2)
            self.assertEqual(spec['budget'], 1024)
            plan['records'][0]['prompt'] = 'wrong'
            run.write_json(src/'plan.json', plan)
            with self.assertRaisesRegex(ValueError, 'Invalid input'):
                run.prepare(task)

    def test_native_capture_edits_resume_and_paired_summary(self):
        task = 'ifbench'
        out = run.OUT/task
        spec = dict(fit=['a'], test=['b'], orders=[''], strength=-1)
        run.write_json(out/'protocol.json', spec)
        receipt = run.digest(out/'protocol.json')
        run.write_json(run.RUNS/task/'plan.json', dict(bank={}))
        records = {(q,'',s):dict(question_id=q, style=s, order='') for q in ('a','b') for s in run.NATURAL}
        calls = []

        def generate(record, **kw):
            calls.append((record,kw))
            angry = record['style']=='angry'
            if kw.get('collect'):
                self.assertEqual(record['question_id'], 'a')
                self.assertEqual(kw['capture_layers'], [0,11])
                means = torch.zeros(2,2,3072)
                if angry:
                    means[0,1] += 4
                    means[1,0] += 7
                return dict(means=means, response='fail', response_tokens=1)
            self.assertEqual(record['question_id'], 'b')
            edits = kw['interventions'] or []
            if edits:
                self.assertFalse(angry)
            return dict(response='pass' if len(edits) == 2 else 'fail', response_tokens=1)

        def score(cache, bank, rows):
            return [dict(strict_prompt=r['response']=='pass', loose_prompt=True) for r in rows]

        with (patch.object(run, 'prepare', return_value=(spec,records,receipt)),
              patch.object(run, 'audio', side_effect=lambda task,spec,r:r),
              patch.object(run.ifbench, 'score', side_effect=score)):
            run.generate_task(task, generate)
            run.generate_task(task, generate)
            self.assertEqual(len(calls),6)
            self.assertEqual([[(e['layer'], e['group'], e['strength'], e['direction'][0].item())
                               for e in kw['interventions']] for _,kw in calls[-2:]],
                             [[(11,'answer',-1,7)],[(0,'audio',-1,4),(11,'answer',-1,7)]])
            path = next((out/'answers/L0+L11').glob('*.json'))
            path.rename(self.root/'paused')
            partial = run.score(task,live=True)
            self.assertEqual(partial['natural strict_prompt angry vs neutral']['n'],2)
            self.assertFalse(any(k.startswith('test') for k in partial))
            self.assertFalse(run.complete(task))
            with self.assertRaisesRegex(ValueError,'Missing answer'):
                run.score(task)
            run.generate_task(task, generate)
            self.assertEqual(len(calls),7)
            results = run.score(task)
            self.assertEqual(results['test strict_prompt L0+L11 vs L11']['wins'],1)
            self.assertTrue(run.complete(task))
            run.write_json(path, dict(protocol='invalid'))
            with self.assertRaisesRegex(ValueError, 'Incompatible answer'):
                run.generate_task(task, generate)
