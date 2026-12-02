"""Use the frozen MathIF angry direction on neutral flipped MathIF and IFBench prompts."""
import argparse
import json
import os
import sys
from pathlib import Path

import diffa_task_steering as tasks

steer = tasks.steer
TARGETS = ("ifbench", "mathif")


def original(task):
    return tasks.BASE[task].with_name(f"diffa-{task}-flipped-angry-x1")


def output(task):
    return Path("outputs") / f"diffa-mathif-angry-strengths-on-{task}"


def recipe_for(target, template):
    # MathIF x1 already exists on these exact inputs.
    strengths = (1., .5, 1.5) if target == "ifbench" else (.5, 1.5)
    arms = {f"mathif-angry-x{s:g}": s for s in strengths}
    records = [dict(row, condition=f"neutral-L31-answer-{arm}", vector_style=arm)
               for row in template["records"] for arm in arms]
    return dict(template, protocol="diffa-flipped-mathif-strength-transfer-v1", collection_ids=[],
                strength=None, mathif_strengths=arms, styles=list(arms), records=records)


def prepare(task):
    import torch
    source_folder = original("mathif")
    within = original(task)
    for folder in (source_folder, within):
        if not (folder / "run_config.json").exists():
            raise FileNotFoundError(f"Missing original angry ×1 run at {folder}")

    # Verify the original target controls, recipe, model, carriers and split.
    template, source = tasks.prepare(task, within)
    src_plan = json.loads((source_folder / "run_config.json").read_text())
    vp = source_folder / "style-vectors.pt"
    obj = torch.load(vp, weights_only=True, map_location="cpu")
    original_math = tasks.BASE["mathif"] / "run_config.json"
    math_bank = json.loads(original_math.read_text())["bank"]
    fit_ids, test_ids = tasks.split("mathif", math_bank)
    vector = obj["vectors"]["angry"]
    if (src_plan["protocol"] != "diffa-within-task-flipped-angry-x1-v1"
            or src_plan["task"] != "mathif" or src_plan["styles"] != ["angry"]
            or src_plan["source_sha256"] != steer.digest(original_math)
            or (src_plan["layer"], src_plan["group"], src_plan["strength"]) != (31, "answer", 1.)
            or any(src_plan[k] != template[k] for k in ("model_revisions", "recipe", "max_new_tokens"))
            or src_plan["collection_ids"] != fit_ids or src_plan["test_ids"] != test_ids
            or obj["collection_ids"] != fit_ids or len(fit_ids) != 210
            or obj["config_sha256"] != steer.digest(source_folder / "run_config.json")
            or set(fit_ids).intersection(template["test_ids"]) or vector.ndim != 1
            or not vector.isfinite().all() or vector.norm() == 0):
        raise ValueError("Incompatible MathIF source vector, model, or fitting split")
    reference = steer.saved(within, template)
    local_vector = steer.digest(within / "style-vectors.pt")
    if (set(reference) != {(q, tasks.LABEL) for q in template["test_ids"]}
            or any(r["vectors_sha256"] != local_vector or r["steered_forwards"] <= 0 for r in reference.values())):
        raise ValueError(f"Incomplete original {task} ×1 comparison")
    plan = dict(recipe_for(task, template), vector_file=str(vp), vector_sha256=steer.digest(vp),
                vector_source_sha256=obj["config_sha256"], within_folder=str(within),
                within_sha256=steer.digest(within / "deliveries.jsonl"),
                within_config_sha256=steer.digest(within / "run_config.json"))
    steer.freeze(output(task) / "run_config.json", plan)
    return plan, source, vector


def run(task, folder, plan, source, vector):
    import torch
    from src.dataloader import build_chat_prompt
    rows = steer.saved(folder, plan, repair=True)
    if len(rows) != len(plan["records"]):
        with steer.gpu_queue(), torch.inference_mode():
            if steer.digest(plan["vector_file"]) != plan["vector_sha256"]:
                raise ValueError("MathIF vector changed while queued")
            backend = steer.carrier.night.DiffaBackend()
            for prompt in {r["prompt"] for r in plan["records"]}:
                tasks.ifbench.pilot.evaluation.context_guard(backend.tokenizer, prompt, build_chat_prompt)
            def generate(record):
                return backend.generate(record, dict(source, prompt=record["prompt"]), capture=False)
            # evaluate() adds its supplied vector at unit strength on every answer forward.
            vectors = {arm: strength * vector for arm, strength in plan["mathif_strengths"].items()}
            steer.evaluate(folder, plan, rows, backend.model.llm_model.model.transformer.blocks,
                           generate, vectors, steer.digest(folder / "run_config.json"), vector_file=plan["vector_file"])
    tasks.summary(task, folder, plan)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run", "summary"))
    parser.add_argument("--targets", nargs="+", choices=TARGETS, default=TARGETS)
    args = parser.parse_args()
    action = args.action
    for index, task in enumerate(args.targets):
        if action == "run" and index:
            # The previous target can retain a CUDA context after releasing the GPU lock.
            # Start fresh before polling nvidia-smi again. Keep the queue PID and shell locks.
            os.execv(sys.executable, [sys.executable, "-u", __file__, "run", "--targets", *args.targets[index:]])
        folder = output(task)
        if action == "summary":
            path = folder / "run_config.json"
            if path.is_file():
                tasks.summary(task, folder, json.loads(path.read_text()))
            else:
                print(f"MathIF vector → {task}: awaiting preparation.")
            continue
        with steer.job_lock(folder):
            plan, source, vector = prepare(task)
            print(f"MathIF vector → {task}: {len(plan['records'])} planned new responses.", flush=True)
            if action == "run":
                run(task, folder, plan, source, vector)


if __name__ == "__main__":
    main()
