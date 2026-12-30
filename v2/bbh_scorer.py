"""Existing BBH task loader, isolated from the DIFFA inference dependencies."""
from pathlib import Path

from .scoring import HarnessTaskScorer
from .utils import digest, freeze


class BBHScorer(HarnessTaskScorer):
    """Load the task-specific release without changing the frozen v2 scoring module."""
    def __init__(self, task, cache):
        import lm_eval
        from lm_eval.tasks._yaml_loader import load_yaml
        folder = Path(lm_eval.__file__).parent/'tasks/bbh/cot_zeroshot'
        config = folder/(task+'.yaml')
        self.config = load_yaml(config)
        self.task_name = 'bbh_cot_zeroshot_'+task
        if self.config['task'] != self.task_name:
            raise ValueError('Unexpected BBH task')
        freeze(cache/'scorer.json', dict(task=self.task_name, version=lm_eval.__version__,
               files={p.name: digest(p) for p in (config, folder/'utils.py', folder/'_cot_zeroshot_template_yaml')}))
