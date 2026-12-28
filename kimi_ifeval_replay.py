"""Reproduce just the unedited Kimi spoken IFEval control on the 254 refit test IDs."""

import argparse
import fcntl
import os
import subprocess
from hashlib import sha256
from pathlib import Path
from statistics import mean

import kimi_ifeval_refit as refit
from kimi_ifeval_refit import old, read, spoken, sweep
from v2.utils import ROOT, digest, freeze, gpu, lock, write_json

OUT = ROOT / "outputs/kimi-ifeval-1024-neutral-replay254"
SCRIPT = Path(__file__).resolve()


def prepare():
    if not (refit.OUT / "protocol.json").is_file():
        raise FileNotFoundError("Expected the completed 254-prompt refit on this host")
    spec, inputs, source = refit.prepare()
    records = list(old.records(spec, inputs, "test"))
    reference = {}
    for q, _, _, key in records:
        text = spoken.answer(refit.OUT, "neutral", key, source)
        if text is None:
            raise ValueError(f"Missing refit control for {q}")
        reference[q] = text
    if len(records) != 254 or len(reference) != 254 or set(reference) != set(spec["test"]):
        raise ValueError("Expected all 254 distinct refit test IDs")
    freeze(
        OUT / "protocol.json",
        dict(
            source=source,
            version=1,
            test=spec["test"],
            control={q: sha256(s.encode()).hexdigest() for q, s in reference.items()},
        ),
    )
    return spec, records, reference, digest(OUT / "protocol.json")


def generate():
    spec, records, _, stamp = prepare()
    model = None
    for i, (q, _, base, key) in enumerate(records, 1):
        # Only a partial replay can supply cached output. The refit is read for comparison only.
        if spoken.answer(OUT, "neutral", key, stamp) is not None:
            continue
        if model is None:
            model = sweep.fit.Kimi(sweep.BUDGET)
            if model.settings != spec["model"] or len(model.layers) != len(sweep.LAYERS):
                raise ValueError("Kimi checkpoint or decoding changed")
        clip = old.checked_input(spoken.RUNS / "ifeval", base)
        result = model.generate(*clip)
        write_json(
            OUT / "answers/neutral" / f"{key}.json",
            dict(q=q, order="", key=key, arm="neutral", protocol=stamp, **result),
        )
        print(f"Fresh neutral {i}/254 {q}", flush=True)


def compare(reference, fresh, before, after):
    if not reference or not reference.keys() == fresh.keys() == before.keys() == after.keys():
        raise ValueError("Unmatched replay IDs")
    metrics = {}
    for mode in ("strict", "loose"):
        for unit in ("prompt", "instructions"):
            key = f"{mode}_{unit}"

            def value(row):
                return mean(row[key]) if unit == "instructions" else int(row[key])

            changed = [q for q in reference if before[q][key] != after[q][key]]
            metrics[key] = dict(
                reference=mean(value(row) for row in before.values()),
                replay=mean(value(row) for row in after.values()),
                changed=changed,
            )
    return dict(
        metrics=metrics,
        changed_text=[q for q in reference if reference[q] != fresh[q]],
        same_text_changed_scores=[
            q for q in reference if reference[q] == fresh[q] and before[q] != after[q]
        ],
    )


def score():
    spec, records, reference, stamp = prepare()
    fresh, rows = {}, []
    for q, _, base, key in records:
        fresh[q] = spoken.answer(OUT, "neutral", key, stamp)
        if fresh[q] is None:
            raise ValueError(f"Incomplete replay at {q}")
        for text in (reference[q], fresh[q]):
            rows.append(dict(base["record"], response=text))
    src = spoken.RUNS / "ifeval"
    scores = sweep.fit.ifeval.score(src / "release", read(src / "plan.json")["bank"], rows)
    before = dict(zip(spec["test"], scores[::2], strict=True))
    after = dict(zip(spec["test"], scores[1::2], strict=True))
    result = compare(reference, fresh, before, after)
    # Check whether today's scorer reproduces the original neutral labels for all four arms.
    source = read(OUT / "protocol.json")["source"]
    drift = {}
    for style in refit.STYLES:
        path = refit.OUT / f"L{refit.LAYER}-x1" / style
        pair = read(path / "paired.json")
        if (
            pair["protocol"] != digest(path / "protocol.json")
            or read(path / "protocol.json")["protocol"] != source
            or pair["scores"][""].keys() != before.keys()
        ):
            raise ValueError(f"Wrong reference scores for {style}")
        drift[style] = [q for q in before if pair["scores"][""][q]["neutral"] != before[q]]
    write_json(
        OUT / "comparison.json",
        dict(protocol=stamp, scores=after, rescored=before, reference_score_changes=drift, **result),
    )


def summary():
    path = OUT / "comparison.json"
    if not path.exists():
        print(len(list((OUT / "answers/neutral").glob("*.json"))), "/ 254 replayed, awaiting scoring")
        if (OUT / "run.log").exists():
            print(*read_tail(), sep="\n")
        return
    result = read(path)
    if result["protocol"] != digest(OUT / "protocol.json"):
        raise ValueError("Stale replay report")
    print("Saved refit neutral vs fresh neutral on 254 prompts")
    print("Changed responses", len(result["changed_text"]))
    for name, m in result["metrics"].items():
        print(f"{name} {m['reference']:.2%} -> {m['replay']:.2%}, {len(m['changed'])} changed")
        if name.endswith("_prompt") and m["changed"]:
            print(*m["changed"])
    print("Same response, different scores", len(result["same_text_changed_scores"]))
    print(
        "Rescored reference differences",
        {k: len(v) for k, v in result["reference_score_changes"].items()},
    )
    print(path)


def read_tail():
    with (OUT / "run.log").open(errors="replace") as stream:
        from collections import deque

        return [line.strip() for line in deque(stream, maxlen=3)]


def start():
    for path in (refit.KIMI_PYTHON, refit.SCORER):
        if not path.is_file():
            raise FileNotFoundError(path)
    prepare()
    env = dict(os.environ, HF_HOME=str(sweep.HUB.parent), HF_HUB_DISABLE_XET="1")
    env.pop("TRANSFORMERS_CACHE", None)
    with (OUT / "worker.lock").open("a") as lease, (OUT / "run.log").open("a") as log:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        child = subprocess.Popen(
            [refit.KIMI_PYTHON, "-u", SCRIPT, "worker"],
            cwd=ROOT,
            env=env,
            start_new_session=True,
            pass_fds=(lease.fileno(),),
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        print(f"Queued neutral replay, PID {child.pid}. Log at {log.name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("start", "summary", "worker", "score"))
    args = parser.parse_args()
    if args.action == "start":
        try:
            start()
        except BlockingIOError:
            print("Replay already queued or running")
    elif args.action == "summary":
        summary()
    elif args.action == "score":
        score()
        summary()
    else:
        import torch

        print("Waiting for the six-task transfer queue and a free GPU.")
        with lock(refit.TRANSFER, wait=True), gpu(), torch.inference_mode():
            print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name())
            generate()
        subprocess.run([refit.SCORER, "-u", SCRIPT, "score"], cwd=ROOT, check=True)
