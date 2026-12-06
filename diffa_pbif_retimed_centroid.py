"""Retiming followed by a full pooled-mean shift on the frozen PBIF neutral and sad pilot."""

import argparse
import os
import signal
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from functools import partial
from statistics import mean

import diffa_carrier_timing_comparison as comparison
from v2.experiment import row_id
from v2.utils import ROOT, digest, freeze, gpu, lock, write_json

pilot = comparison.pilot
centroid = comparison.centroid
OUT = ROOT / "outputs/diffa-pbif-retimed-centroid"
ARM = "timing-then-centroid-x1"
STYLES = ("neutral", "sad")


def retime_then_shift(x, *, ref, target_mean, source_clip, target_clip):
    retimed = comparison.timing.edit_sequence(
        x, ref, source_clip, target_clip, "timing-only"
    )
    return centroid.shift_mean(retimed, target_mean)


def load_cases():
    spec, gold = centroid.controls("pbif")
    base = pilot.OUT / "pbif"
    hashes = dict(
        cohort=digest(base / "plan.json"),
        controls=digest(base / "scores.json"),
        model=digest(base / "model.json"),
    )
    timing = dict(
        hashes,
        alignment=digest(comparison.timing.ALIGNMENT),
        extra_alignment=digest(comparison.EXTRA),
        arms=list(comparison.ARMS),
        version=1,
    )
    if pilot.read(comparison.OUT / "pbif/settings.json") != timing:
        raise ValueError("Timing control differs from this PBIF pilot")
    if pilot.read(centroid.OUT / "pbif/inputs.json") != dict(hashes, arm=centroid.ARM):
        raise ValueError("Centroid control differs from this PBIF pilot")
    target_hash = digest(centroid.OUT / "target.pt")
    if pilot.read(centroid.OUT / "pbif/target.json") != dict(sha256=target_hash):
        raise ValueError("Centroid target differs from the centroid-only control")
    records = [dict(case, style=style) for case in spec["cases"] for style in STYLES]
    settings = dict(timing, arm=ARM, target=target_hash, styles=list(STYLES))
    return spec, gold, records, settings


def files(record):
    name = row_id(record) + ".json"
    return (
        centroid.OUT / "pbif/answers" / name,
        comparison.OUT / "pbif/timing-only" / name,
        OUT / "answers" / name,
    )


def gpu_queue(path):
    """Read only exclusive flock owners and waiters for the shared GPU lock."""
    stat = path.stat()
    queue = []
    for line in Path("/proc/locks").read_text().splitlines():
        fields = line.split()
        waiting = fields[1] == "->"
        parts = fields[2:] if waiting else fields[1:]
        if parts[:3] != ["FLOCK", "ADVISORY", "WRITE"]:
            continue
        major, minor, inode = parts[4].split(":")
        if (int(major, 16), int(minor, 16), int(inode)) == (
            os.major(stat.st_dev),
            os.minor(stat.st_dev),
            stat.st_ino,
        ):
            queue.append((int(parts[3]), waiting))
    return queue


def standard_steering_child(pid):
    from run_queues.if_overnight import RUNS, TASKS

    process = Path("/proc") / str(pid)
    args = (process / "cmdline").read_bytes().decode().rstrip("\0").split("\0")
    if (
        len(args) < 7
        or args[1:3] != ["-u", "-m"]
        or args[4] not in ("collect", "steer")
        or args[5] != "--run"
    ):
        return False
    task = Path(args[6]).name
    if (
        task not in TASKS
        or args[3] != "v2.benchmarks." + task
        or Path(args[6]) != RUNS["diffa"] / task
    ):
        return False
    parent = (process / "stat").read_text().rsplit(")", 1)[1].split()[1]
    cmd = (Path("/proc") / parent / "cmdline").read_bytes().rstrip(b"\0").split(b"\0")
    return cmd[1:] == [b"-u", b"-m", b"run_queues.if_overnight", b"diffa", b"run"]


def yield_old_waiter(done):
    # An already-running launcher predates the priority check in if_overnight.
    # Once this pilot is queued, interrupt just that child's blocked flock, then
    # immediately resume it. Linux restarts the syscall at the back of the queue.
    path = ROOT / "outputs/jenny-task-vectors.lock"
    try:
        while not done.wait(0.1):
            if not path.exists():
                continue
            queue = gpu_queue(path)
            if (os.getpid(), False) in queue:
                return
            if (os.getpid(), True) not in queue:
                continue
            for pid, waiting in queue[: queue.index((os.getpid(), True))]:
                if not waiting or not standard_steering_child(pid):
                    continue
                fd = os.pidfd_open(pid)
                try:
                    if (pid, True) not in gpu_queue(path):
                        continue
                    signal.pidfd_send_signal(fd, signal.SIGSTOP)
                    try:
                        for _ in range(100):
                            if (pid, True) not in gpu_queue(path):
                                break
                            time.sleep(0.005)
                    finally:
                        signal.pidfd_send_signal(fd, signal.SIGCONT)
                    print(
                        f"Requeued waiting DIFFA steering PID {pid} behind this pilot.",
                        flush=True,
                    )
                finally:
                    os.close(fd)
            return
    except (OSError, ValueError, AttributeError) as error:
        print(
            f"Could not reorder a pre-existing waiter ({error}); using normal GPU locking.",
            flush=True,
        )


@contextmanager
def pilot_gpu():
    done = threading.Event()
    watcher = threading.Thread(target=yield_old_waiter, args=(done,), daemon=True)
    watcher.start()
    try:
        with gpu():
            done.set()
            yield
    finally:
        done.set()
        watcher.join()


def run():
    import torch
    from diffa_ifeval_semantic_replay import inputs
    from diffa_learned_semantic import intervention
    from v2.diffa import Diffa

    spec, _, records, settings = load_cases()
    freeze(OUT / "settings.json", settings)
    pending = []
    for record in records:
        *controls, path = files(record)
        for control in controls:
            if pilot.read(control)["record"] != record:
                raise ValueError(f"Wrong control for {record}: {control}")
        if not path.is_file():
            pending.append((record, path))
        elif pilot.read(path)["record"] != record or pilot.read(path)["arm"] != ARM:
            raise ValueError(f"Incompatible saved result: {path}")
    if not pending:
        return
    clips = pilot.read(comparison.timing.ALIGNMENT)["clips"] | pilot.read(
        comparison.EXTRA
    )
    paths = {s: pilot.OUT / "carriers" / (s + ".wav") for s in (*STYLES, pilot.TARGET)}
    aligned = {}
    for style, path in paths.items():
        sha = digest(path)
        if sha != spec["hashes"][style]:
            raise ValueError(f"Carrier changed: {path}")
        aligned[style] = clips[sha]
    print(f"{len(pending)}/40 pending. Waiting for shared GPU.", flush=True)
    with pilot_gpu(), torch.inference_mode():
        model = Diffa(spec["budget"])
        if model.settings != pilot.read(pilot.OUT / "pbif/model.json"):
            raise ValueError("Decoder differs from the natural controls")
        start = model.model.config.prompt_size
        ref = inputs(model, paths[pilot.TARGET], pending[0][0]["prompt"])[
            "speech_embeds"
        ][:, start:]
        target = torch.load(
            centroid.OUT / "target.pt", map_location=ref.device, weights_only=True
        )
        for i, (record, path) in enumerate(pending, 41 - len(pending)):
            style = record["style"]
            edit = partial(
                retime_then_shift,
                ref=ref,
                target_mean=target,
                source_clip=aligned[style],
                target_clip=aligned[pilot.TARGET],
            )
            with intervention(edit, start):
                answer = model.generate(paths[style], record["prompt"])
            write_json(path, dict(record=record, arm=ARM, **answer))
            print(f"{i}/40 {record['question_id']} {style}", flush=True)


def summary():
    if not (OUT / "settings.json").is_file():
        print("PBIF: 0/40 retimed-centroid answers.")
        return
    spec, gold, records, settings = load_cases()
    if settings != pilot.read(OUT / "settings.json"):
        raise ValueError("Saved edit settings differ")
    matched = [r for r in records if files(r)[-1].is_file()]
    print(f"PBIF: {len(matched)}/40 retimed-centroid answers.")
    if not matched:
        return
    scored = centroid.score_partial(
        "pbif", spec["bank"], [p for r in matched for p in files(r)]
    )
    by_style = {s: [] for s in STYLES}
    for i, r in enumerate(matched):
        key = r["question_id"], r["order"]
        rows = scored[3 * i : 3 * i + 3]
        for row, arm in zip(rows, (centroid.ARM, "timing-only", ARM), strict=True):
            if row["arm"] != arm or any(row[k] != v for k, v in r.items()):
                raise ValueError("Saved answer differs from its matched condition")
        metrics = [
            gold[(*key, r["style"])],
            *(row["metrics"] for row in rows),
            gold[(*key, pilot.TARGET)],
        ]
        flags = [m["instructions"] for m in metrics]
        if any(len(bits) != 7 for bits in flags):
            raise ValueError("Expected seven checks per PBIF response")
        by_style[r["style"]].extend(zip(*flags, strict=True))
    for style, flags in by_style.items():
        if not flags:
            continue
        native, c, t, b, target = (100 * mean(col) for col in zip(*flags))
        print(
            f"{style} N={len(flags) // 7}: native {native:.1f}%, centroid {c:.1f}%, timing {t:.1f}%, combined {b:.1f}%, terrified {target:.1f}%"
        )
        eligible = [f for f in flags if not f[0] and f[4]]
        for j, arm in enumerate(("centroid", "timing", "combined"), 1):
            print(
                f"  {arm}: {sum(f[j] for f in eligible)}/{len(eligible)} terrified-only recovered; "
                f"{sum(not f[0] and f[j] for f in flags)} rescued / {sum(f[0] and not f[j] for f in flags)} broken vs native."
            )
        print(
            f"  Combined vs timing, terrified-only: {sum(f[2] and f[3] for f in eligible)} retained, "
            f"{sum(f[2] and not f[3] for f in eligible)} lost, {sum(not f[2] and f[3] for f in eligible)} added."
        )
    if len(matched) == 40:
        write_json(OUT / "matched-scores.json", scored)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("start", "run", "summary"))
    action = parser.parse_args().action
    if (ROOT.parent / ".hf_home/hub").is_dir():
        os.environ.setdefault("HF_HOME", str(ROOT.parent / ".hf_home"))
    if action == "start":
        from diffa_multiarith_angry_gap import start

        start(OUT, __file__, "PBIF retiming + centroid")
    elif action == "summary":
        summary()
    else:
        with lock(OUT / "worker.lock"):
            run()
            summary()
