"""Stage exact historical Kimi inputs by checksum and new styles by their Azure request."""

import gzip
import io
import json
import os
import tarfile
import wave
import zipfile
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from run_queues.kimi_phi_space import ANSWER_HEADROOM, wait_for_space
from v2 import azure
from v2.utils import ROOT, atomic_bytes, digest, read_rows, write_json
from v2.workflow import main as stage

RUNS = ROOT / "outputs/v2/kimi-spoken-2048"
STYLES = ("neutral", "angry", "sad", "happy", "terrified")
TOTAL = dict(ifeval=2540, pbif=1980, ifbench=1500, mathif=2100)
MISSING_RUNS = ROOT / "outputs/v2/kimi-spoken-missing-emotions-1024"
MISSING_STYLES = ("happy", "sad", "terrified")
MISSING_TOTAL = {"ifbench": 900, "mathif": 1260}
REFERENCE = ROOT / "data/kimi-spoken-missing-emotions-controls.json"
ARCHIVES = {
    "ifeval": ("jenny-six-datasets-audio-*.zip", "jenny-terrified-math-ifeval.zip"),
    "pbif": ("kimi-pbif-spoken-audio.zip", "pbif-spoken-happy-sad-terrified.zip"),
    "ifbench": ("kimi-ifbench-spoken-inputs.tar.gz",),
    "mathif": ("mathif-spoken-inputs.tar.gz",),
}


def save_clip(run, key, data, checksum, source):
    with wave.open(io.BytesIO(data)) as wav:
        n = wav.getnframes()
        if (wav.getframerate(), wav.getsampwidth(), wav.getnchannels()) != (
            24000,
            2,
            1,
        ):
            raise ValueError(f"Unexpected audio format: {source}")
        if n <= 0 or len(wav.readframes(n)) != 2 * n:
            raise ValueError(f"Incomplete WAV: {source}")
    path = run / "audio" / (key + ".wav")
    if isinstance(source, Path):
        # clip_path verifies the target bytes against this receipt before every run.
        tmp = path.with_suffix(".link")
        tmp.unlink(missing_ok=True)
        tmp.symlink_to(source.resolve())
        tmp.replace(path)
    else:
        atomic_bytes(path, data)
    write_json(
        path.with_suffix(".json"),
        dict(clip_id=key, audio_sha256=checksum, seconds=n / 24000, source=str(source)),
    )


def prepare_audio(
    task, synthesize=False, workspace=Path("/workspace"), *, missing_emotions=False
):
    with gzip.open(ROOT / "data/kimi-spoken-if-source.json.gz", "rt") as stream:
        reference = json.load(stream)[task]
    runs, totals = (MISSING_RUNS, MISSING_TOTAL) if missing_emotions else (RUNS, TOTAL)
    styles = MISSING_STYLES if missing_emotions else STYLES
    run = runs / task
    with TemporaryDirectory() as directory:
        bank = Path(directory) / "bank.json"
        write_json(bank, reference["bank"])
        stage(
            task,
            [
                "prepare",
                "--run",
                str(run),
                "--model",
                "kimi",
                "--placement",
                "spoken",
                "--bank",
                str(bank),
                "--budget",
                "1024" if missing_emotions else "2048",
                "--styles",
                *styles,
                *(["--unpaired"] if missing_emotions else []),
            ],
        )
    plan = json.loads((run / "plan.json").read_text())
    if len(plan["records"]) != totals[task]:
        raise ValueError(f"Wrong cohort size for {task}")
    (run / "audio").mkdir(exist_ok=True)
    historical = {(q, o, s): (h, size) for q, o, s, h, size in reference["clips"]}
    wanted = defaultdict(list)
    new = {}
    for row in plan["records"]:
        key = row["clip"]
        rec = historical.get((row["question_id"], row["order"], row["style"]))
        receipt = run / "audio" / (key + ".json")
        path = receipt.with_suffix(".wav")
        if receipt.exists() and path.is_file():
            saved = json.loads(receipt.read_text())
            if digest(path) != saved["audio_sha256"] or (
                rec and rec[0] != saved["audio_sha256"]
            ):
                raise ValueError(f"Changed recording: {path}")
            continue
        sibling = (
            (RUNS if missing_emotions else MISSING_RUNS)
            / task
            / "audio"
            / (key + ".wav")
        )
        if not rec and sibling.is_file() and sibling.with_suffix(".json").is_file():
            other = json.loads(sibling.with_suffix(".json").read_text())
            if other["clip_id"] != key or other["audio_sha256"] != digest(sibling):
                raise ValueError(f"Changed shared recording: {sibling}")
            save_clip(
                run, key, sibling.read_bytes(), other["audio_sha256"], sibling.resolve()
            )
            continue
        if rec:
            wanted[rec].append(key)
        else:
            request = plan["requests"][key]
            new[request["audio_id"], request["ssml"]] = key
    sizes = {size for h, size in wanted}

    def historical_wav(size, read, source):
        if size in sizes and wanted:
            data = read()
            h = sha256(data).hexdigest()
            for key in wanted.pop((h, size), []):
                save_clip(run, key, data, h, source)

    # Look for existing WAVs first, without traversing model caches or the new output itself.
    for folder, dirs, names in os.walk(ROOT / "outputs"):
        dirs[:] = [
            d
            for d in dirs
            if not d.startswith(("hf-", "."))
            and d not in (RUNS.name, MISSING_RUNS.name)
        ]
        directory = Path(folder)
        if "plan.jsonl" in names and new and task in str(directory).lower():
            for row in read_rows(directory / "plan.jsonl"):
                pair = row.get("question_id"), row.get("request")
                if pair in new and row.get("provider") == "azure":
                    path = directory / row["audio_path"]
                    if path.is_file():
                        data = path.read_bytes()
                        save_clip(
                            run, new.pop(pair), data, sha256(data).hexdigest(), path
                        )
        if wanted:
            for name in names:
                if name.endswith(".wav"):
                    path = directory / name
                    if path.is_file():
                        historical_wav(path.stat().st_size, path.read_bytes, path)
    for parent in (workspace, ROOT, ROOT / "outputs"):
        for pattern in ARCHIVES[task]:
            for path in sorted(parent.glob(pattern)):
                if not wanted:
                    break
                if path.suffix == ".zip":
                    with zipfile.ZipFile(path) as z:
                        for member in z.infolist():
                            if member.filename.endswith(".wav"):
                                historical_wav(
                                    member.file_size,
                                    lambda: z.read(member),
                                    f"{path}:{member.filename}",
                                )
                else:
                    with tarfile.open(path, "r|gz") as tar:
                        for member in tar:
                            if member.isfile() and member.name.endswith(".wav"):
                                historical_wav(
                                    member.size,
                                    lambda: tar.extractfile(member).read(),
                                    f"{path}:{member.name}",
                                )
    missing = sorted(h for h, size in wanted)
    write_json(runs / f"{task}-missing.json", missing)
    if missing or (new and not synthesize):
        print(
            f"{task}: missing {len(missing)} historical WAV hashes and {len(new)} new-style WAVs. "
            f"Input archives: {', '.join(ARCHIVES[task])}.",
            flush=True,
        )
        return False
    for (_, ssml), key in new.items():
        if missing_emotions:
            wait_for_space(run, ANSWER_HEADROOM)
        data = azure.synthesize(ssml)
        if missing_emotions:
            wait_for_space(run, ANSWER_HEADROOM + len(data))
        save_clip(run, key, data, sha256(data).hexdigest(), "Azure synthesis")
    return True
