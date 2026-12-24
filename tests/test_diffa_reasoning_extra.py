import json
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import MagicMock, patch

import torch

import diffa_reasoning_extra as extra


class ExtraReasoningTests(TestCase):
    def test_scalar_asdiv_only(self):
        values = ['5 (pens)', '5 (pens)', '2.75 (dollars)', '4; 7', '2 (pens); 4 (cups)',
                  '9:45', 'Yes', '1/3', '8']
        rows = ''.join(f'<Problem ID="p{i}"><Body>Case {max(i, 1)}</Body>'
                       f'<Question>How many?</Question><Answer>{value}</Answer>'
                       '<Formula>secret</Formula></Problem>' for i, value in enumerate(values))
        data = f'<root><ProblemSet>{rows}</ProblemSet></root>'
        split = extra.split('asdiv', data)
        self.assertEqual(split, extra.split('asdiv', data))
        self.assertEqual(set(split['bank']), {'p0', 'p2', 'p8'})
        self.assertEqual(split['excluded']['p1'], 'duplicate of p0')
        self.assertEqual((len(split['collection_ids']), len(split['test_ids'])), (1, 2))
        for q, item in split['bank'].items():
            self.assertEqual(item['question'], f'Case {max(int(q[1:]), 1)} How many?')
            if q in split['collection_ids']:
                self.assertNotIn('answer', item)
            else:
                self.assertEqual(item['answer'], values[int(q[1:])].split()[0])
        with self.assertRaisesRegex(ValueError, 'Conflicting'):
            extra.split('asdiv', data.replace('5 (pens)', '6 (pens)', 1))

    def test_gsm1k_arrow_split(self):
        import pyarrow as pa
        table = pa.table({'question': ['one?', 'two?', 'three?'], 'answer': [1, 2, 3]})
        buf = pa.BufferOutputStream()
        with pa.ipc.new_stream(buf, table.schema) as writer:
            writer.write_table(table)
        data = buf.getvalue().to_pybytes()
        result = extra.split('gsm1k', data)
        self.assertEqual(result, extra.split('gsm1k', data))
        self.assertEqual(len(result['test_ids']), 2)
        self.assertEqual(result['bank'][result['collection_ids'][0]], {'question': 'two?'})
        for q in result['test_ids']:
            self.assertEqual(result['bank'][q]['answer'], str(1 + int(q.split('_')[-1])))

    def test_math500_all_answers_without_solutions(self):
        rows = [('one', '-2'), ('two', '0'), ('three', r'\frac{3}{5}'), ('four [asy]x[/asy]', '5')]
        data = '\n'.join(json.dumps(dict(problem=q, answer=a, solution='hidden')) for q, a in rows)
        result = extra.split('math500', data.encode())
        self.assertFalse(result['excluded'])
        self.assertEqual(len(result['test_ids']), 2)
        for i, (question, gold) in enumerate(rows):
            q = f'math500_{i:04d}'
            expected = dict(question=question)
            if q in result['test_ids']:
                expected['answer'] = gold
            self.assertEqual(result['bank'][q], expected)

    def test_signed_bbh_split(self):
        data = json.dumps(dict(examples=[dict(input=f'(-{i} * 2) =', target=str(-2*i))
                                         for i in range(1, 251)]))
        split = extra.split('bbh_multistep', data)
        fit, test = split['collection_ids'], split['test_ids']
        self.assertEqual((len(fit), len(test), len(set(fit + test))), (125, 125, 250))
        for q in test:
            i = int(q.split('_')[-1]) + 1
            self.assertEqual(split['bank'][q], dict(question=f'(-{i} * 2) =', answer=str(-2*i)))

    def test_triples_and_resume(self):
        task = 'bbh_multistep'
        data = json.dumps(dict(examples=[dict(input=f'{i} - 10 =', target=str(i-10)) for i in range(4)]))
        model = MagicMock()
        model.generate.side_effect = [dict(response=x) for x in ('bad', 'ok', 'bad', 'bad', 'ok', 'ok')]
        event = dict(step=1, delta=torch.ones(4096))

        def mock_score(cache, bank, rows):
            return [{'flexible-numeric': r['response'] == 'ok'} for r in rows]

        with TemporaryDirectory() as tmp, patch.object(extra, 'OUT', Path(tmp)), \
                patch.object(extra, 'SOURCES', {task: ('url', 'checksum', 4)}), \
                patch.object(extra, 'release_file', return_value=data), \
                patch.object(extra.divergence, 'cohort') as cohort, \
                patch.object(extra.gsm8k, 'score', side_effect=mock_score), \
                patch.object(extra.divergence.pilot, 'measure', return_value=event) as measure, \
                redirect_stdout(StringIO()):
            paths = {style: Path(tmp) / style for style in ('neutral', 'angry')}
            for style, path in paths.items():
                path.write_text(style)
            cohort.return_value = SimpleNamespace(paths=paths, settings={'budget': 1024})
            run, = extra.prepare()
            self.assertEqual(run.plan['settings']['budget'], 512)
            self.assertEqual(run.plan['seed'], 42)
            for _ in range(2):
                for arm in extra.ARMS:
                    run.generate(model, None, arm)
            self.assertEqual([c.args[0] for c in model.generate.call_args_list],
                             [paths[s] for s in ('neutral', 'angry', 'neutral') for _ in range(2)])
            prompts = [c.args[1] for c in model.generate.call_args_list]
            self.assertEqual(prompts, [r['prompt'] for r in run.rows('test_ids')] * 3)
            self.assertIn('below', prompts[0])
            self.assertEqual([c.args[-2:] for c in measure.call_args_list],
                             [(r['prompt'], 'angry') for r in run.rows('collection_ids')])
            self.assertEqual(model.steer.call_count, 2)
            for call in model.steer.call_args_list:
                self.assertEqual(call.args[::2], (31, 1.0))
            stats = extra.read(run.root / 'steered-angry/paired-summary.json')
            self.assertEqual(stats['neutral']['flexible-numeric']['wins'], 1)
            self.assertEqual(stats['natural-angry']['flexible-numeric']['wins'], 2)
            self.assertEqual(extra.read(run.root / 'natural-angry/paired-summary.json')
                             ['neutral']['flexible-numeric']['losses'], 1)
            extra.summary()
            one = run.answers('steered-angry', live=True)[1:]
            run.evaluate('steered-angry', one, live=True)
            self.assertEqual(extra.read(run.root / 'steered-angry/paired-summary.json'), stats)
            path = next((run.root / 'natural-angry/answers').glob('*.json'))
            extra.write_json(path, dict(extra.read(path), vector='wrong'))
            with self.assertRaisesRegex(ValueError, 'Incompatible'):
                run.answers('natural-angry', live=True)
