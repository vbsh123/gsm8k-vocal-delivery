"""Natural DIFFA evaluation with the written benchmark prompt and a spoken Jenny carrier."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from statistics import mean
import subprocess
import sys

import diffa_task_steering as tasks
import ifeval_carrier as carrier
from collie_placement import flipped_carriers
from diffa_model_receipts import model_revisions
from pbif_emotions import PHRASE, paired_mean
from winning_diffa_sweeps import atomic_text, digest, freeze

REFERENCE = Path(__file__).parent / "data/flipped_natural_controls.json"
SIX = ("neutral", "angry", "happy", "sad", "terrified", "unfriendly")
EXTRA = ("happy", "sad", "terrified")
VOICE = "en-US-JennyNeural"
SIZES = {"ifeval": 541, "mathif": 210, "ifbench": 150}


def inputs(task):
    if task == "ifeval":
        return tasks.steer.written.bank()
    if task == "mathif":
        return tasks.mathif.release()
    return {f"ifbench_{r['key']}": r for r in tasks.ifbench.benchmark.setup_official()}


def ifeval_audio(folder):
    from shutil import copyfile
    old = {**flipped_carriers(folder), **tasks.added_carriers(folder)}
    all_clips = {}
    e2v = []
    for rate in carrier.RATES:
        directory = folder/"carriers"/f"rate{rate:+d}"
        directory.mkdir(parents=True, exist_ok=True)
        if rate == 0:
            for style, clip in old.items():
                path = directory/f"q00000-azure-{style}.wav"
                if not path.exists():
                    tmp = path.with_suffix(".tmp")
                    copyfile(clip["audio_file"], tmp)
                    tmp.replace(path)
                if digest(path) != clip["audio_sha256"]:
                    raise ValueError(f"Different rate-zero {style} carrier")
        clips = carrier.carrier_clips(folder/"carriers", SIX, phrase=PHRASE, rates=(rate,))
        all_clips.update(clips)
        freeze(directory/"classification-inputs.json", {s:clips[rate,s]["audio_sha256"] for s in SIX})
        subprocess.run([os.getenv("EMOTION_PYTHON", ".venv-emotion/bin/python"), "-u", "classify_cloud_smoke.py",
                        "--path", str(directory), "--device", "cpu"], check=True)
        predictions = carrier.pilot.read_rows(directory/"results-emotion2vec.jsonl")
        if len(predictions) != len(SIX) or {p["requested_style"] for p in predictions} != set(SIX):
            raise ValueError("Incomplete carrier classifications")
        for row in predictions:
            style = row["requested_style"]
            wav = Path(clips[rate,style]["audio_file"])
            if row["audio_path"] != wav.name or row["voice"] != VOICE or row["model"] != "emotion2vec/emotion2vec_plus_large":
                raise ValueError("Mismatched emotion2vec result")
            e2v.append(dict(row, rate=rate, audio_sha256=clips[rate,style]["audio_sha256"]))
            print(f"E2V {rate:+d}% {style}: {row['emotion']} ({max(row['scores']):.1%})", flush=True)
    freeze(folder/"carrier-e2v.json", e2v)
    return all_clips


def make_plan(task, folder, ref, bank, clips):
    ids = ref["ids"]
    if len(ids) != SIZES[task] or len(set(ids)) != len(ids):
        raise ValueError(f"Unexpected {task} cohort")
    bank = {q:bank[q] for q in ids}
    checksum = hashlib.sha256(json.dumps(bank, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    if checksum != ref["bank_sha256"]:
        raise ValueError(f"Changed official {task} problems or constraints")
    if task == "ifbench" and any(digest(tasks.ifbench.benchmark.UPSTREAM/name) != h for name,h in ref["verifier_hashes"].items()):
        raise ValueError("IFBench verifier differs from the original run")
    records = []
    styles = SIX if task == "ifeval" else EXTRA
    for q in ids:
        rate = ref["rates"][q] if task == "ifeval" else 0
        prompt = tasks.mathif.prompt(bank[q]) if task == "mathif" else bank[q]["prompt"]
        for style in styles:
            clip = clips[rate,style]
            records.append(dict(question_id=q, condition=style, style=style, voice=VOICE,
                                audio_file=clip["audio_file"], audio_sha256=clip["audio_sha256"],
                                carrier_rate=rate, spoken_prompt=PHRASE, prompt=prompt))
    return dict(protocol="diffa-flipped-natural-long-carrier-v1", model="diffa", task=task,
                name=folder.name, seed=42, recipe=ref["recipe"], max_new_tokens=ref["recipe"]["max_new_tokens"],
                reference_sha256=digest(REFERENCE), bank=bank, records=records)


def score(task, bank, rows):
    if not rows:
        return []
    if task == "mathif":
        metrics = tasks.mathif.official_scores([bank[r["question_id"]] for r in rows], [r["response"] for r in rows])
        return [{k:v[i] for k,v in metrics.items()} for i in range(len(rows))]
    official = carrier.official if task == "ifeval" else tasks.ifbench.benchmark
    evaluator = official.official_scorer()
    return [official.score(bank[r["question_id"]], r["response"], evaluator) for r in rows]


def report(task, folder, plan, ref, export):
    if plan["reference_sha256"] != digest(REFERENCE):
        raise ValueError("Reference changed since preparation")
    rows = list(carrier.pilot.saved(folder, plan).values())
    print(f"{task} flipped natural: {len(rows)}/{len(plan['records'])} answers.", flush=True)
    if not rows:
        return
    scores = score(task, plan["bank"], rows)
    groups = {s:{} for s in SIX}
    for r,value in zip(rows,scores,strict=True):
        groups[r["style"]][r["question_id"]] = value
    if task != "ifeval":
        groups["neutral"] = ref["neutral"]
    if export:
        atomic_text(folder/"official-scored.jsonl", "".join(json.dumps(dict(r,official_scores=v))+"\n"
                    for r,v in zip(rows,scores,strict=True)))
    for style in SIX[1:] if task == "ifeval" else EXTRA:
        ids = [q for q in ref["ids"] if q in groups[style] and q in groups["neutral"]]
        if not ids:
            continue
        for metric in (("correct","hard","soft") if task == "mathif" else ("strict","loose")):
            a,b = [[groups[s][q][metric] for q in ids] for s in ("neutral",style)]
            if task != "mathif":
                bits = [[bit for obj in arm for bit in obj["instructions"]] for arm in (a,b)]
                print(f"  {metric} individual neutral {sum(bits[0])}/{len(bits[0])} → {style} {sum(bits[1])}/{len(bits[1])}")
                a,b = [[obj["prompt"] for obj in arm] for arm in (a,b)]
            if metric == "soft":
                diff = [y-x for x,y in zip(a,b)]
                stats = paired_mean(diff)
                p = 1. if all(d == 0 for d in diff) else stats["p"]
                ci = [0.,0.] if all(d == 0 for d in diff) else stats["ci95_pp"]
            else:
                stats = carrier.paired(list(zip(a,b)))
                p,ci = stats["mcnemar_exact_p"],stats["ci95_gain_pp"]
            print(f"  {metric} neutral → {style} (N={len(ids)}): {mean(a):.1%} → {mean(b):.1%}, "
                  f"{100*(mean(b)-mean(a)):+.2f} pp, 95% CI {ci}, p={p}")
    if task == "ifeval":
        common = [q for q in ref["ids"] if all(q in groups[s] for s in SIX)]
        if common:
            metrics = {(q,s):dict(metrics={m:groups[s][q][m]["prompt"] for m in ("strict","loose")})
                       for q in common for s in SIX[1:]}
            for m in ("strict","loose"):
                test = carrier.emotion_test(metrics,common,SIX[1:],m)
                print(f"  {m} across five emotions (N={len(common)}): Q={test['q']:.3f}, df=4, asymptotic p={test['p_asymptotic']:.5g}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=SIZES)
    parser.add_argument("action", choices=("run","summary"))
    args = parser.parse_args()
    task = args.task
    folder = Path("outputs")/("diffa-ifeval-flipped-long-six" if task=="ifeval" else f"diffa-{task}-flipped-heldout-natural-emotions")
    ref = json.loads(REFERENCE.read_text())[task]
    config = folder/"run_config.json"
    if args.action == "summary":
        if config.is_file():
            report(task, folder, json.loads(config.read_text()), ref, export=False)
        else:
            print(f"{task}: awaiting preparation.")
        return
    with carrier.pilot.job_lock(folder):
        bank = inputs(task)
        clips = ifeval_audio(folder) if task == "ifeval" else {(0,s):v for s,v in tasks.added_carriers(folder).items()}
        plan = make_plan(task, folder, ref, bank, clips)
        freeze(config, plan)
        freeze(folder/"model-revisions.json",model_revisions())
        if len(carrier.pilot.saved(folder, plan, repair=True)) < len(plan["records"]):
            score(task,plan["bank"],[dict(question_id=ref["ids"][0],response="Preflight.")])
            with carrier.pilot.gpu_queue():
                from src.dataloader import build_chat_prompt
                carrier.pilot.generate(folder, plan, carrier.night.DiffaBackend(), build_chat_prompt)
        report(task,folder,plan,ref,export=True)


if __name__ == "__main__":
    main()
