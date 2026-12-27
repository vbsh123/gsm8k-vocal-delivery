import json
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import MagicMock, patch

import diffa_gsm_angry_660 as pilot
from v2.utils import digest, write_json


class AngryTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = Path(tmp.name)
        original = pilot.original
        paths = {s: base / s for s in ('neutral', *original.EMOTIONS)}
        for s, f in paths.items():
            f.write_text(s)
        ref = SimpleNamespace(settings={'budget': 1024}, paths=paths)
        for p in (patch.object(pilot, 'OUT', base / 'pilot'),
                  patch.object(original, 'OUT', base / 'original'),
                  patch.object(original.divergence, 'cohort', return_value=ref)):
            p.start()
            self.addCleanup(p.stop)
        self.source = original.task_root('gsm8k')
        self.plan = original.make_plan('gsm8k', original.full_gsm8k(), {'budget': 512}, paths)
        write_json(self.source / 'plan.json', self.plan)
        self.records = original.Run('gsm8k', self.plan, paths).rows('test_ids')
        self.metrics = dict.fromkeys(('strict-match', 'flexible-extract', 'flexible-numeric',
                                     'format-compliant'), True)
        for arm in ('neutral', 'angry'):
            folder = self.source / arm
            write_json(folder / 'protocol.json', dict(plan=digest(self.source / 'plan.json'),
                       arm=arm, sign=None if arm == 'neutral' else 'angry-neutral'))
            vector = None
            if arm == 'angry':
                (folder / 'direction.pt').write_bytes(b'original vector')
                vector = digest(folder / 'direction.pt')
            receipt = digest(folder / 'protocol.json')
            with (folder / 'scores.jsonl').open('w') as f:
                for record in reversed(self.records):
                    f.write(json.dumps(dict(record=record, vector=vector, protocol=receipt,
                                            response='#### 1', metrics=self.metrics)) + '\n')

    def test_original_prompt_unchanged_and_only_angry_audio(self):
        run, controls = pilot.prepare()
        self.assertEqual(len(run.rows('test_ids')), 660)
        self.assertEqual(run.rows('test_ids'), self.records)
        self.assertIn('Give concise step-by-step reasoning', self.records[0]['prompt'])
        self.assertEqual(run.treatment(pilot.ARM), ('angry', None))
        self.assertEqual(controls['angry'][0]['record'], self.records[0])
        self.assertEqual(run.plan['strength'], 0)
        model = MagicMock()
        model.generate.return_value = dict(response='#### 1', response_tokens=4)
        with patch.object(run, 'score', return_value=[self.metrics]*660), redirect_stdout(StringIO()):
            pilot.check_scorer(run, controls)
            pilot.evaluate(run, controls, model)
            pilot.evaluate(run, controls, None)
        self.assertEqual(model.generate.call_count, 660)
        model.steer.assert_not_called()
        for call, record in zip(model.generate.call_args_list, self.records, strict=True):
            self.assertEqual(call.args, (run.paths['angry'], record['prompt']))
        results = pilot.original.read(pilot.OUT / pilot.ARM / 'summary.json')
        self.assertEqual(set(results), {'neutral', 'angry'})
        self.assertEqual(results['neutral']['n'], 660)

    def test_wrong_scorer_rejected(self):
        run, controls = pilot.prepare()
        with patch.object(run, 'score', return_value=[{}]*660), self.assertRaises(ValueError):
            pilot.check_scorer(run, controls)

    def test_changed_control_rejected(self):
        (self.source / 'angry/direction.pt').write_bytes(b'other')
        with self.assertRaisesRegex(ValueError, 'Control mismatch'):
            pilot.prepare()
