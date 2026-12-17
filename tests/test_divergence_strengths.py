from contextlib import nullcontext, redirect_stdout
from io import StringIO
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import torch

import diffa_divergence_1k as d
import divergence_strengths as queue
import kimi_livebench_natural as lb
import kimi_spoken_divergence as k
from v2.utils import digest, lock, write_json


class QueueTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.output = StringIO()
        for ctx in (redirect_stdout(self.output), patch.object(d, 'OUT', self.root / 'diffa'),
                    patch.object(d.pilot, 'OUT', self.root / 'pilot'),
                    patch.object(k, 'OUT', self.root / 'kimi'), patch.object(k.sweep, 'OUT', self.root / 'layer'),
                    patch.object(k, 'HANDOFF', self.root / 'handoff'),
                    patch.object(lb, 'RUN', self.root / 'natural'), patch.object(lb, 'SOURCE', self.root / 'phi')):
            ctx.__enter__()
            self.addCleanup(ctx.__exit__, None, None, None)

    def test_order_scope_and_totals(self):
        for name, n, count in [('diffa', 84, 19012), ('kimi', 83, 18282)]:
            jobs = list(queue.grid(name))
            self.assertEqual(len(set(jobs)), n)
            self.assertEqual(list(dict.fromkeys(x for t,s,x in jobs)), [-2, -1.5, -1, -.5, .5, 1.5, 2])
            self.assertEqual({s for t,s,x in jobs}, {'angry', 'happy', 'sad', 'terrified'})
            self.assertEqual({t for t,s,x in jobs}, {'ifeval', 'mathif', 'pbif'})
            sizes = dict(ifeval=271 if name == 'diffa' else 254, mathif=210, pbif=198)
            self.assertEqual(sum(sizes[t] for t,s,x in jobs), count)
            self.assertEqual(('ifeval', 'angry', 2) in jobs, name == 'diffa')
            self.assertEqual([x for t,s,x in jobs], sorted(x for t,s,x in jobs))

    def test_diffa_negative_uses_frozen_direction_and_resumes(self):
        vector = torch.ones(4096)
        source = d.folder('ifeval', 'angry') / 'direction.pt'
        d.save_tensor(source, dict(protocol='same', direction=vector))
        before = digest(source)
        data = MagicMock(task='ifeval', paths={'neutral': 'carrier'})
        data.protocol.return_value = 'same'
        data.rows.return_value = [dict(question_id=str(i), order='', style='neutral', prompt='query')
                                  for i in range(2)]
        model = MagicMock()
        model.generate.side_effect = [dict(response='1'), InterruptedError, dict(response='2')]
        with self.assertRaises(InterruptedError):
            d.generate(model, None, data, 'angry', -1.5)
        d.generate(model, None, data, 'angry', -1.5)
        self.assertEqual(model.generate.call_count, 3)
        layer, delta, strength = model.steer.call_args.args
        self.assertEqual((layer, strength), (31, -1.5))
        self.assertTrue(torch.equal(delta, vector))
        self.assertEqual(digest(source), before)
        self.assertFalse((source.parent / 'answers').exists())
        self.assertEqual(len(list((d.folder('ifeval', 'angry', -1.5) / 'answers').glob('*'))), 2)
        d.save_tensor(source, dict(protocol='same', direction=vector*2))
        with self.assertRaises(ValueError):
            d.generate(model, None, data, 'angry', -1.5)

    def test_diffa_waits_then_holds_priority_across_scoring(self):
        data = MagicMock(settings={})
        actions = []
        def check_wait(*args, **kwargs):
            with self.assertRaises(BlockingIOError), lock(d.OUT / 'worker.lock'):
                pass
            self.assertFalse(kwargs['resume_after'])
            return lock(self.root / 'gate')
        def note(label):
            def record(*args, **kw):
                with self.assertRaises(BlockingIOError), lock(self.root / 'gate'):
                    pass
                actions.append(label)
            return record
        with (patch.object(d.pilot, 'priority', side_effect=check_wait),
              patch.object(d, 'cohort', return_value=data),
              patch.object(d, 'complete', side_effect=[True]*12 + [True, False, True]),
              patch.object(queue, 'grid', return_value=list(queue.grid('diffa'))[:2]),
              patch.object(queue, 'gpu', return_value=nullcontext()),
              patch.object(d, 'Diffa', return_value=MagicMock(settings={})),
              patch.object(d, 'generate', side_effect=note('generate')),
              patch.object(queue, 'invoke', side_effect=note('score'))):
            queue.diffa_worker(d)
        self.assertEqual(actions, ['generate', 'score'])

    def test_kimi_layer_bank_and_negative_strength(self):
        vector = k.sweep.OUT / 'vectors.pt'
        k.save_tensor(vector, dict(protocol='fit', ids=['f'], vectors=torch.ones(28, 3)))
        write_json(k.sweep.OUT / 'selection.json', dict(vectors=digest(vector), protocol='fit'))
        record = dict(question_id='q', style='neutral', order='')
        key = k.row_id(record)
        inputs = {('q', '', 'neutral'): dict(record=record)}
        spec = dict(task='ifeval', model={}, fit=['f'], test=['q'], orders=[''])
        model = MagicMock(settings={}, layers=[torch.nn.Linear(3, 3) for _ in range(28)])
        model.generate.return_value = dict(response='saved')
        write_json(k.OUT / 'ifeval/answers/neutral' / (key+'.json'),
                   dict(protocol='p', arm='neutral', key=key, response='base'))
        with (patch.object(k.sweep.overnight, 'WIDTH', 3), patch.object(k, 'original_sweep'),
              patch.object(k, 'neutral_source', return_value=(None, None)),
              patch.object(k, 'checked_input', return_value=('audio', 'prompt')),
              patch.object(k.sweep, 'intervention', return_value=nullcontext()) as edit,
              patch.object(k.sweep, 'collect') as collect):
            for _ in range(2):
                k.generate_arm(model, None, 'ifeval', 'angry', 22, -.5, (spec, inputs, 'p'), reuse=True)
            model.generate.assert_called_once_with('audio', 'prompt')
            self.assertEqual(edit.call_args.args[1], ('all', 22, -.5))
            collect.assert_not_called()
            write_json(k.sweep.OUT / 'selection.json', dict(vectors='bad', protocol='fit'))
            with self.assertRaises(ValueError):
                k.sweep_vectors(spec, inputs, 'p', 'angry')

    def test_kimi_handoff_and_failure_before_sweep(self):
        calls = []
        def scored(*args):
            for path in (k.folder(22, 1) / 'worker.lock', k.HANDOFF / 'queue.lock'):
                with self.assertRaises(BlockingIOError), lock(path):
                    pass
            calls.append('x1')
            return True
        with (patch.object(k, 'all_scored', side_effect=scored), patch.object(k, 'read'),
              patch.object(k, 'prior_ifeval', return_value=True),
              patch.object(lb, 'prepare', return_value={}),
              patch.object(queue, 'invoke', side_effect=lambda py,m,a,**kw: calls.append(a)),
              patch.object(lb, 'score', side_effect=lambda plan: calls.append('score')) as score):
            queue.kimi_worker(k)
            self.assertEqual(calls, ['x1', 'natural', 'score', 'generate'])
            calls.clear()
            score.side_effect = RuntimeError
            with self.assertRaises(RuntimeError):
                queue.kimi_worker(k)
            self.assertEqual(calls, ['x1', 'natural'])

    def test_livebench_only_reuses_verified_phi_audio(self):
        bank = {str(i): dict(prompt=str(i)) for i in range(2)}
        (lb.SOURCE / 'release').mkdir(parents=True)
        with (patch.object(lb, 'TOTAL', 10), patch.object(lb.livebench, 'examples', return_value=bank),
              patch.object(lb.livebench, 'score', return_value=[dict(strict_prompt=True)]*3),
              patch.object(lb.recordings, 'audio') as synth):
            args = lb.Namespace(run=lb.SOURCE, bank=None, ids=None, limit=None, model='phi4',
                                placement='spoken', styles=list(lb.STYLES), budget=1024,
                                voice='en-US-JennyNeural', intensity=1.5, instruction=lb.livebench.INSTRUCTION)
            lb.examples.prepare(lb.livebench, 'livebench', args)
            plan = k.read(lb.SOURCE / 'plan.json')
            hashes = {}
            for key in plan['requests']:
                path = lb.SOURCE / 'audio' / (key+'.wav')
                path.parent.mkdir(exist_ok=True)
                path.write_bytes(b'wave')
                hashes[key] = digest(path)
                write_json(path.with_suffix('.json'), dict(clip_id=key, audio_sha256=hashes[key]))
            write_json(lb.SOURCE / 'protocol.json', dict(plan=digest(lb.SOURCE / 'plan.json'), hashes=hashes))
            self.assertEqual(lb.prepare(), dict(plan, model='kimi'))
            with patch.object(lb.experiment, 'generate') as generate:
                lb.generate()
                generate.assert_called_once_with(lb.RUN, dict(plan, model='kimi'))
            path.write_bytes(b'changed')
            with self.assertRaises(ValueError):
                lb.prepare()
            synth.assert_not_called()

    def test_missing_audio_no_implicit_spend_and_dry_run(self):
        with (patch.object(lb, 'TOTAL', 5), patch.object(lb.livebench, 'examples',
              return_value={'q': dict(prompt='livebench')}),
              patch.object(lb.livebench, 'score', return_value=[dict(strict_prompt=True)]*3),
              patch.object(lb.recordings, 'audio') as synth,
              patch.dict('os.environ', AZURE_SPEECH_KEY='dummy', AZURE_SPEECH_REGION='dummy')):
            with self.assertRaisesRegex(RuntimeError, 'No audio was synthesized'):
                lb.prepare()
            lb.prepare(synthesize=True, check_only=True)
            synth.assert_not_called()
            self.assertFalse((lb.RUN / 'recordings.json').exists())

    def test_optional_temporary_audio_and_persistent_scores(self):
        lb.RUN.mkdir(parents=True)
        scratch = self.root / 'shm'
        scratch.mkdir()
        with (patch.object(lb, 'SHM', scratch),
              patch.object(lb.shutil, 'disk_usage',
                           side_effect=lambda root: MagicMock(free=10**11 if root == scratch else 10**8))):
            audio = lb.audio_dir({'requests': ['clip']}, True)
            self.assertEqual(audio.resolve().parent, scratch)
            self.assertEqual(lb.audio_dir({'requests': ['clip']}, True), audio)
        for path in ('plan.json', 'model.json', 'recordings.json', 'natural/scores.jsonl', 'natural/summary.json'):
            write_json(lb.RUN / path, {})
        write_json(lb.RUN / 'completed.json', lb.completion())
        audio.resolve().rmdir()
        self.assertTrue(lb.completed())
        write_json(lb.RUN / 'natural/summary.json', {'edited': True})
        with self.assertRaises(ValueError):
            lb.completed()

    def test_display_paired_and_continuous_scores(self):
        queue.display('mathif','sad',-2,{'hard': dict(neutral=.2, edited=.25, gain_pp=5,
                      wins=5, losses=0, mcnemar_exact_p=.0625), 'soft': dict(native=.4, steered=.5,
                      gain_pp=10, p=.03, ci95_pp=[1, 19])})
        self.assertIn('McNemar p=0.0625', self.output.getvalue())
        self.assertIn('paired t p=0.03', self.output.getvalue())
