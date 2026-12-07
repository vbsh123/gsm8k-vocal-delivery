"""Evaluate Jenny spoken math with Qwen2.5-Omni-7B, audio input and text output.

Defaults to a three-question smoke. --num-questions 0 evaluates all eligible
clips independently; paired reports then intersect questions for each delivery
comparison. Emotion labels do not restrict generation.
"""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import random
import time
import wave

import numpy as np
import torch

from cloud_tts_smoke import STYLES, AZURE_EXTRA_STYLES
from compare_cloud_accuracy import PROMPT, read, summarize_deliveries
from scoring import score_response

from qwen_omni_text import MODEL, REVISION, SYSTEM_PROMPT, conversation as chat, generate_text, load_model

RESULTS = "results-qwen-omni.jsonl"
SETTINGS = "qwen-omni-settings.json"


def select_tasks(paths, styles, num_questions):
    groups = {}
    for folder in paths:
        for task in read(folder / "plan.jsonl"):
            if task["provider"] != "azure" or task["style"] not in styles:
                continue
            audio = folder / task["audio_path"]
            with wave.open(str(audio), "rb") as handle:
                duration = handle.getnframes() / handle.getframerate()
            if not 0 < duration <= 30:
                continue
            key = (task["question_id"], task["voice"])
            group = groups.setdefault(key, {})
            group[task["style"]] = (folder, task)
    keys = sorted(groups)
    if num_questions:
        # A small smoke compares exactly the same questions in every style.
        keys = [k for k in keys if all(s in groups[k] for s in styles)][:num_questions]
    return [groups[key][style] for key in keys for style in styles if style in groups[key]]


def conversation(prompt=PROMPT):
    return chat(prompt)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--paths", nargs="+", type=Path)
    p.add_argument("--styles", nargs="+", choices=STYLES+AZURE_EXTRA_STYLES,
                   default=None)
    p.add_argument("--num-questions", type=int, default=3,
                   help="Smoke: up to N complete same-question/voice groups. 0: all eligible clips.")
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument("--summary-only", action="store_true")
    p.add_argument('--task',choices=['gsm8k','commonsenseqa'],default='gsm8k')
    args = p.parse_args()
    args.paths=args.paths or [Path('outputs/azure-commonsenseqa500' if args.task=='commonsenseqa' else 'outputs/azure-jenny-next500')]
    args.styles=args.styles or (list(STYLES) if args.task=='commonsenseqa' else ['neutral','angry','happy','sad','terrified','shouting'])
    task_prompt,score_fn= PROMPT,score_response
    results_name,settings_name=RESULTS,SETTINGS
    if args.task=='commonsenseqa':
        from evaluate_commonsense_audio import PROMPT as task_prompt,score_choice,report as choice_report
        score_fn=score_choice
        results_name,settings_name='results-qwen-commonsenseqa.jsonl','qwen-commonsenseqa-settings.json'
    args.paths = [folder.resolve() for folder in args.paths]
    selected = select_tasks(args.paths, args.styles, args.num_questions)
    folders = sorted({folder for folder, _ in selected})
    saved = {folder: {r["audio_path"]: r for r in read(folder/results_name)}
             if (folder/results_name).exists() else {} for folder in folders}
    recipe = dict(model=MODEL, revision=REVISION, transformers="4.52.4", prompt=task_prompt,
                  system_prompt=SYSTEM_PROMPT, max_new_tokens=args.max_new_tokens,
                  seed=args.seed, do_sample=False, dtype="bfloat16", attention="sdpa",
                  sample_rate=16000, max_audio_seconds=30, return_audio=False)
    for folder in folders:
        settings = folder/settings_name
        if settings.exists() and json.loads(settings.read_text()) != recipe:
            p.error(f"Settings differ in {settings}; use a separate result folder for a new recipe.")
        if saved[folder] and not settings.exists():
            p.error(f"Answers exist without settings: {settings}")
    pending = [(folder, task) for folder, task in selected if task["audio_path"] not in saved[folder]]
    n_questions = len({(task["question_id"], task["voice"]) for _, task in selected})
    print(f"Selected {len(selected)} clips from {n_questions} question/voice groups; "
          f"{len(pending)} pending. All requested styles, without emotion filtering.", flush=True)
    print("Clips by delivery:", dict(Counter(task["style"] for _, task in selected)), flush=True)
    if args.prepare_only:
        for folder, task in selected:
            print(task["question_id"], task["style"], folder/task["audio_path"])
        return
    if pending and not args.summary_only:
        # Avoid inherited cache paths such as /models; keep downloaded assets
        # under the workspace unless the caller deliberately chose HF_HOME.
        cache = Path(os.environ.get("HF_HOME") or "outputs/hf-qwen-omni").expanduser().resolve()
        os.environ["HF_HOME"] = str(cache)
        os.environ["HF_HUB_CACHE"] = str(cache/"hub")
        os.environ["HUGGINGFACE_HUB_CACHE"] = str(cache/"hub")
        os.environ.pop("TRANSFORMERS_CACHE", None)
        (cache/"hub").mkdir(parents=True, exist_ok=True)
        model, processor = load_model()
        print(f"Loaded Qwen; GPU allocated: {torch.cuda.memory_allocated()/2**30:.2f} GiB", flush=True)
        for folder in folders:
            (folder/settings_name).write_text(json.dumps(recipe, indent=2)+"\n")
        text = processor.apply_chat_template(conversation(task_prompt), tokenize=False, add_generation_prompt=True)
        for index, (folder, task) in enumerate(pending, 1):
            random.seed(args.seed)
            np.random.seed(args.seed)
            torch.manual_seed(args.seed)
            torch.cuda.manual_seed_all(args.seed)
            start = time.monotonic()
            print(f"[{index}/{len(pending)}] {task['question_id']} {task['style']}", flush=True)
            response, output_tokens = generate_text(model, processor, folder/task["audio_path"],
                                                    text, args.max_new_tokens)
            score = score_fn(response, str(task["answer"]).rsplit("####", 1)[-1].strip())
            row = {**{key: task[key] for key in ("audio_path", "question_id", "voice", "style")},
                   **recipe, **score, "response": response, "output_tokens": output_tokens,
                   "generation_seconds": time.monotonic()-start}
            with (folder/results_name).open("a") as handle:
                handle.write(json.dumps(row)+"\n")
                handle.flush()
            saved[folder][task["audio_path"]] = row
            print(f"  correct={score['correct']} answer={score['predicted_answer']} "
                  f"seconds={row['generation_seconds']:.1f}\n{response}\n", flush=True)
    tasks = [{**task, "audio_path": str(folder/task["audio_path"])} for folder, task in selected]
    answers = {str(folder/name): row for folder in folders for name, row in saved[folder].items()}
    if args.task=='commonsenseqa':
        choice_report(args.paths[0],list(answers.values()),'summary-qwen-commonsenseqa.json')
    else:summarize_deliveries(tasks, answers, args.styles)
    print(f"Saved answers: {results_name} in each source folder. Existing DIFFA answers are separate.")


if __name__ == "__main__":
    main()
