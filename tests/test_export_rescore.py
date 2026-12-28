import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import export_rescore as export


class ExportTests(unittest.TestCase):
    def test_transfer_assignment(self):
        vox = list(export.jobs('vox'))
        self.assertEqual(len(vox), 9)
        self.assertTrue(all('terrified' not in arm and n == 660 for _, arm, n in vox))
        self.assertEqual(len(list(export.jobs('diffa'))), 34)
        self.assertEqual(sum(n for _, _, n in export.jobs('rerun')), 1125)

    def test_partial_export_and_duplicates(self):
        with TemporaryDirectory() as tmp, patch.object(export, 'ROOT', Path(tmp)/'repo'):
            base = export.base('vox')
            task, arm, _ = next(export.jobs('vox'))
            folder = base/task/arm
            folder.mkdir(parents=True)
            line = json.dumps(dict(record=dict(question_id='q1'), response='raw answer'))+'\n'
            path = folder/'scores.jsonl'
            path.write_text(line)
            with ZipFile(export.export('vox')) as z:
                self.assertIsNone(z.testzip())
                self.assertEqual(json.loads(z.read('manifest.json'))['counts'][task+'/'+arm], [1, 660])
                self.assertEqual(z.read(task+'/'+arm+'/answers.jsonl').decode(), line)
            path.write_text(line*2)
            with self.assertRaises(ValueError):
                export.records(folder, 660)

    def test_composition_raw_files(self):
        with TemporaryDirectory() as tmp, patch.object(export, 'ROOT', Path(tmp)/'repo'):
            folder = export.base('kimi')/'ifeval-full271'
            folder.mkdir(parents=True)
            trials = [dict(name='mix'+str(i)) for i in range(34)]
            (folder/'plan.json').write_text(json.dumps(dict(trials=trials)))
            self.assertEqual(len(list(export.jobs('kimi'))), 37)
            (folder/'mix0/answers').mkdir(parents=True)
            row = dict(record=dict(question_id='q'), response='answer')
            (folder/'mix0/answers/001.json').write_text(json.dumps(row))
            self.assertEqual(export.records(folder/'mix0', 271), [row])
