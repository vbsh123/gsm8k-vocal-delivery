"""Released instruction checkers, harness scoring, and paired comparisons."""

import hashlib
import json
import random
from copy import deepcopy
from fractions import Fraction
from math import comb
from pathlib import Path
from statistics import mean, stdev


def instruction_score(example, response, evaluator):
    inp = evaluator.InputExample(
        **deepcopy({k: example[k] for k in ("key", "prompt", "instruction_id_list", "kwargs")})
    )
    result = {}
    for mode in ("strict", "loose"):
        random.seed(42)
        checker = getattr(evaluator, "test_instruction_following_" + mode)
        checked = checker(inp, {inp.prompt: response})
        result[mode] = dict(
            prompt=bool(checked.follow_all_instructions),
            instructions=[bool(x) for x in checked.follow_instruction_list],
        )
    return result


class HarnessTaskScorer:
    """Score saved responses through the installed task's filters and process_results API."""

    def __init__(self, task_name, cache):
        import importlib.metadata

        import lm_eval
        from lm_eval.tasks._yaml_loader import load_yaml

        root = Path(lm_eval.__file__).parent
        if task_name in ("gsm8k", "gsm8k_cot"):
            filename = "gsm8k-cot.yaml" if task_name == "gsm8k_cot" else "gsm8k.yaml"
            config_path = root / "tasks/gsm8k" / filename
        elif task_name in (
            "bbh_cot_zeroshot_web_of_lies",
            "bbh_cot_zeroshot_tracking_shuffled_objects_three_objects",
            "bbh_cot_zeroshot_object_counting",
            "bbh_cot_zeroshot_multistep_arithmetic_two",
            "bbh_cot_zeroshot_tracking_shuffled_objects_seven_objects",
            "bbh_cot_zeroshot_navigate",
        ):
            name = task_name.removeprefix("bbh_cot_zeroshot_")
            config_path = root / f"tasks/bbh/cot_zeroshot/{name}.yaml"
        else:
            objects = task_name.removeprefix("bbh_cot_zeroshot_logical_deduction_").removesuffix(
                "_objects"
            )
            if objects not in ("three", "five", "seven"):
                raise ValueError("Unsupported saved-answer task")
            config_path = root / f"tasks/bbh/cot_zeroshot/logical_deduction_{objects}_objects.yaml"
        self.config = load_yaml(config_path)
        self.task_name = task_name
        distribution = importlib.metadata.distribution("lm_eval")
        direct_url = json.loads(distribution.read_text("direct_url.json") or "{}")
        self.provenance = dict(
            repository="EleutherAI/lm-evaluation-harness",
            installed_version=lm_eval.__version__,
            revision=direct_url.get("vcs_info", {}).get("commit_id"),
            task=task_name,
            api="ConfigurableTask.build_all_requests/apply_filters/process_results",
            files={
                str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in [
                    config_path,
                    root / "api/task.py",
                    root / "api/metrics.py",
                    root / "filters/extraction.py",
                ]
            },
            adaptation="Saved audio-generated responses supplied as task instances; official filters and exact-match metric unchanged. No new model inference or retrospective response truncation. Few-shot prompting is not rerun.",
        )
        if task_name not in ("gsm8k", "gsm8k_cot"):
            for name in ("_cot_zeroshot_template_yaml", "utils.py"):
                p = config_path.parent / name
                self.provenance["files"][str(p.relative_to(root))] = hashlib.sha256(
                    p.read_bytes()
                ).hexdigest()
        cache = Path(cache)
        cache.mkdir(parents=True, exist_ok=True)
        (cache / "api-provenance.json").write_text(json.dumps(self.provenance, indent=2) + "\n")

    def score(self, responses, docs):
        from datasets import Dataset, DatasetDict
        from lm_eval.api.task import ConfigurableTask

        if len(responses) != len(docs):
            raise ValueError("Response/document count differs")
        results = {entry["name"]: [] for entry in self.config["filter_list"]}
        if not responses:
            return results
        config = deepcopy(self.config)
        config.update(
            custom_dataset=lambda **kwargs: DatasetDict({"test": Dataset.from_list(docs)}),
            training_split=None,
            validation_split=None,
            test_split="test",
            fewshot_split=None,
            num_fewshot=0,
        )
        task = ConfigurableTask(config=config)
        task.build_all_requests()
        if len(task.instances) != len(responses):
            raise ValueError("Saved responses and harness task instances differ")
        for instance, response in zip(task.instances, responses):
            instance.resps = [response]
        task.apply_filters()
        for instance in task.instances:
            for name, prediction in instance.filtered_resps.items():
                correct = task.process_results(instance.doc, [prediction])["exact_match"]
                results[name].append(dict(prediction=prediction, correct=bool(correct)))
        return results


def numeric_equal(a, b):
    try:
        return Fraction(a.replace(",", "").replace("$", "").strip()) == Fraction(
            b.replace(",", "").replace("$", "").strip()
        )
    except (ValueError, ZeroDivisionError):
        return False


def numeric_within_tolerance(a, b, tolerance="0.1"):
    try:
        left = Fraction(a.replace(",", "").replace("$", "").strip())
        right = Fraction(b.replace(",", "").replace("$", "").strip())
        return abs(left - right) <= Fraction(tolerance)
    except (ValueError, ZeroDivisionError):
        return False


def paired(values):
    import numpy as np

    n = len(values)
    b = sum(x for x, y in values)
    s = sum(y for x, y in values)
    w = sum(y and not x for x, y in values)
    l = sum(x and not y for x, y in values)
    d = w + l
    p = min(1.0, 2 * sum(comb(d, i) for i in range(min(w, l) + 1)) / 2**d)
    draws = np.random.default_rng(42).multinomial(n, [w / n, l / n, (n - d) / n], size=200000)
    ci = np.percentile(100 * (draws[:, 0] - draws[:, 1]) / n, [2.5, 97.5]).tolist()
    return dict(
        pairs=n,
        baseline_correct=b,
        steered_correct=s,
        gain_pp=100 * (s - b) / n,
        wins=w,
        losses=l,
        mcnemar_exact_p=p,
        ci95_gain_pp=ci,
    )


def paired_mean(differences):
    """Question-level paired mean difference and two-sided t interval/test."""
    from scipy.stats import t

    n = len(differences)
    estimate = 100 * mean(differences)
    if n < 2 or len(set(differences)) == 1:
        return dict(gain_pp=estimate, ci95_pp=None, p=None)
    se = 100 * stdev(differences) / n**0.5
    margin = float(t.ppf(0.975, n - 1)) * se
    return dict(
        gain_pp=estimate,
        ci95_pp=[estimate - margin, estimate + margin],
        p=float(2 * t.sf(abs(estimate) / se, n - 1)),
    )


def checks(item, verifier, response):
    bits = []
    for key, kwargs in zip(item["instruction_id_list"], item["kwargs"], strict=True):
        instruction = verifier[key](key)
        instruction.build_description(**kwargs)
        bits.append(bool(response.strip() and instruction.check_following(response)))
    return bits


def math_scores(task, cache, bank, rows, tolerance=False, *, report_extraction=False):
    scorer = HarnessTaskScorer(task, cache)
    examples = [bank[row["question_id"]] for row in rows]
    if task == "gsm8k":
        docs = [dict(question=item["question"], answer=str(item["answer"])) for item in examples]
    else:
        docs = [dict(input=item["original_input"], target=item["original_target"]) for item in examples]
    scores = scorer.score([r["response"] for r in rows], docs)
    metrics = []
    for i, item in enumerate(examples):
        result = {name: values[i]["correct"] for name, values in scores.items()}
        if task == "gsm8k":
            prediction = scores["flexible-extract"][i]["prediction"]
            if report_extraction:
                result["number-extracted"] = prediction != "[invalid]"
            gold = str(item["answer"]).rsplit("####", 1)[-1].strip()
            result["flexible-numeric"] = numeric_equal(prediction, gold)
            result["format-compliant"] = scores["strict-match"][i]["prediction"] != "[invalid]"
            if tolerance:
                result["author-tolerance"] = numeric_within_tolerance(prediction, gold)
        metrics.append(result)
    return metrics
