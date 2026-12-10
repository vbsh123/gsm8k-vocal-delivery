import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

import diffa_flipped_1k_queue as queue
from v2.utils import freeze, lock, write_json


class OneKQueue(unittest.TestCase):
    def test_grid_and_heldout_baselines(self):
        refs = queue.reference()
        all_arms = []
        totals = []
        for phase in queue.PHASES:
            phase_arms = [a for task in queue.TASKS for a in queue.arms(phase, task)]
            totals.append(len(phase_arms))
            all_arms.extend(phase_arms)
        self.assertEqual(totals, [48, 64, 48, 48])
        self.assertEqual(len({a.folder for a in all_arms}), 208)
        self.assertEqual({a.strength for a in all_arms if a.source == a.target and a.style == 'neutral'},
                         {-2,-1,-.5,.5,1.5,-1.5,2})
        for a in all_arms:
            data = refs[a.target]
            self.assertFalse(set(data['split']['test_ids']) & set(refs[a.source]['split']['collection_ids']))
            for q in data['split']['test_ids']:
                for order in (('tau+1', 'tau-1') if a.target == 'pbif' else ('',)):
                    k = queue.experiment.row_id(dict(question_id=q, order=order, style=a.style))
                    self.assertIn(k, data['scores'])

    def test_handoff_holds_one_gate_and_resumes_only_after_success(self):
        for fail in (False, True):
            with self.subTest(fail=fail), tempfile.TemporaryDirectory() as d:
                root = Path(d)
                gate = root/'gate.lock'
                calls = []
                def run(cmd, **kwargs):
                    with self.assertRaises(BlockingIOError), lock(gate):
                        pass
                    self.assertTrue((root/'priority.requested').exists())
                    calls.append(tuple(cmd[-2:]))
                    if fail and len(calls) == 6:
                        raise RuntimeError('interrupted')
                with patch.object(queue, 'OUT', root), patch.object(queue, 'GATE', gate), patch.object(queue, 'prepare'), \
                     patch('diffa_ifeval_active_2k.stop_session') as stop, patch.object(queue.subprocess, 'run', side_effect=run), \
                     patch.object(queue.overnight, 'start') as resume:
                    if fail:
                        with self.assertRaisesRegex(RuntimeError, 'interrupted'):
                            queue.execute()
                        resume.assert_not_called()
                        self.assertTrue((root/'priority.requested').exists())
                        self.assertFalse((root/'completed.json').exists())
                    else:
                        queue.execute()
                        self.assertEqual(calls, [(p,t) for p in queue.PHASES for t in queue.TASKS])
                        resume.assert_called_once_with('diffa', 'active', 2)
                        self.assertFalse((root/'priority.requested').exists())
                        self.assertTrue((root/'completed.json').exists())
                    stop.assert_called_once()

    def test_saved_fractional_transfer_is_reused_only_with_its_vector_and_strength(self):
        with tempfile.TemporaryDirectory() as d, patch.object(queue,'ROOT',Path(d)), patch.object(queue,'OUT',Path(d)/'new'):
            arm = queue.Arm('mathif','mathif','angry','neutral',.5)
            base = Path(d)/'outputs/diffa-mathif-angry-strengths-on-mathif'
            r = dict(question_id='q', order='', style='neutral', clip='clip', prompt='a question')
            key = queue.experiment.row_id(r)
            cfg = dict(protocol='diffa-flipped-mathif-strength-transfer-v1', vector_sha256='v', strength=None,
                       model_revisions={'model':'sha'}, layer=31, group='answer', max_new_tokens=1024,
                       mathif_strengths={'mathif-angry-x0.5':.5}, records=[])
            freeze(base/'run_config.json', cfg)
            from json import dumps
            old = dict(r, run_config_sha256=queue.digest(base/'run_config.json'), response='42', vectors_sha256='v',
                       vector_style='mathif-angry-x0.5', steered_forwards=4, audio_sha256=queue.overnight.natural.WAV_HASHES['neutral'])
            (base/'deliveries.jsonl').write_text(dumps(old)+'\n')
            meta = dict(checkpoint=cfg['model_revisions'])
            for a, v in [(arm,'other'), (queue.Arm('mathif','mathif','angry','neutral',-.5),'v')]:
                queue.import_old(a,dict(legacy_sha256=v),meta,{key:r},'test')
                self.assertFalse((a.folder/'answers'/f'{key}.json').exists())
            queue.import_old(arm,dict(legacy_sha256='v'),meta,{key:r},'test')
            self.assertEqual(queue.read(arm.folder/'answers'/f'{key}.json')['response'],'42')

    def test_fractional_hook_uses_the_starting_styles_control_and_skips_saved_answers(self):
        with tempfile.TemporaryDirectory() as d, patch.object(queue, 'OUT', Path(d)):
            a = queue.Arm('ifeval','ifeval','angry','sad',1)
            base = {'strict_prompt':False, 'loose_prompt':True}
            plan = dict(budget=1024, records=[dict(question_id='q',order='',style='sad',clip='c',prompt='question')],
                        requests={'c':dict(style='sad')},bank={'q':{}})
            key = queue.experiment.row_id(plan['records'][0])
            ref = dict(split={'test_ids':['q']}, scores={key:base})
            run=Path(d)/'ifeval'
            write_json(run/'model.json',dict(budget=1024))
            write_json(run/'plan.json',plan)
            from contextlib import nullcontext
            with patch.object(queue,'reference',return_value={'ifeval':ref}), patch.object(queue,'arms',return_value=[a]), \
                 patch.object(queue,'direction',return_value=(dict(direction=torch.ones(2)),'vector-hash')), \
                 patch.object(queue,'import_v2'), patch.object(queue,'import_old'), patch.object(queue,'gpu',return_value=nullcontext()), \
                 patch.object(queue,'clip_path',return_value=run/'model.json'), patch.dict(queue.overnight.natural.WAV_HASHES,sad=queue.digest(run/'model.json')), \
                 patch('v2.diffa.Diffa') as init, patch('v2.benchmarks.ifeval.score',return_value=[dict(strict_prompt=True,loose_prompt=True)]):
                model=init.return_value
                model.settings=dict(budget=1024)
                model.generate.return_value=dict(response='hi')
                queue.target_run('cross-emotion','ifeval')
                queue.target_run('cross-emotion','ifeval')
                init.assert_called_once_with(1024,'answer')
                model.generate.assert_called_once()
                self.assertEqual(queue.read(a.folder/'paired-summary.json')['answers'],1)
