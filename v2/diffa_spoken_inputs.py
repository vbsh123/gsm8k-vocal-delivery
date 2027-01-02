"""Use exactly the spoken Kimi inputs on DIFFA. No synthesis or resampling here."""
from hashlib import sha256
from importlib import import_module
import gzip
import json
import os
from pathlib import Path
import tarfile
from tempfile import NamedTemporaryFile
from zipfile import ZipFile

from . import kimi_reasoning as reasoning, kimi_spoken
from .benchmarks import mathif
from .examples import canonical_split
from .experiment import row_id
from .utils import ROOT, atomic_bytes, digest, freeze, read_rows

BASE = ROOT / "outputs/diffa-spoken-L31"
RAM = Path("/dev/shm")
STYLES = ["neutral", *reasoning.STYLES]
# SHA256 of sorted [question ID, style, WAV SHA256] triples from the paper responses.
EXTRA = "05e02338e1374cd6959666b228e30714c9e6c2c24d729fe2e6a8a567adde88cf"
MATH = "mathif-spoken-inputs.tar.gz"
MORE = "mathif-extra.tar.gz"


class MissingAudio(FileNotFoundError):
    pass


def source(task):
    with gzip.open(ROOT / "data/kimi-spoken-if-source.json.gz") as f:
        return json.load(f)[task]


def check_extra(index):
    if len(index) != 1260 or sha256(json.dumps(sorted(index)).encode()).hexdigest() != EXTRA:
        raise ValueError("Expected all 1260 original Happy, Sad and Terrified MathIF clips")


def pack():
    """Run on Kimi. Follow source symlinks, never include answers or environment files."""
    target = RAM / MORE
    if target.exists():
        raise FileExistsError(target)
    paths, index = {}, []
    for name in ["kimi-spoken-missing-emotions-1024", "kimi-spoken-2048"]:
        run = ROOT / "outputs/v2" / name / "mathif"
        if not (run / "plan.json").exists():
            continue
        for r in reasoning.read(run / "plan.json")["records"]:
            q, s = r["question_id"], r["style"]
            if s not in STYLES[2:] or (q, s) in paths:
                continue
            path = run / "audio" / (r["clip"] + ".wav")
            if path.is_file():
                index.append([q, s, digest(path)])
                paths[q, s] = path
    check_extra(index)
    print("Verified 1260 original WAVs. Packing", target, flush=True)
    with NamedTemporaryFile(dir=RAM) as tmp:
        with tarfile.open(fileobj=tmp, mode="w:gz", compresslevel=1, dereference=True) as z:
            for key in sorted(paths):
                z.add(paths[key], arcname="/".join(key)+".wav", recursive=False)
        tmp.flush()
        os.link(tmp.name, target)
    print("Copy to original DIFFA at", target)


def archive(name):
    # A recovery worker pins individual uploads after checking the complete files.
    pinned = os.environ.get("DIFFA_VERIFIED_UPLOADS")
    if pinned:
        paths = json.loads(pinned)
        if name in paths:
            path = Path(paths[name])
            if path.name != name or not path.is_file():
                raise MissingAudio(f"Missing verified input {name}")
            return path
    for root in [RAM, ROOT.parent, ROOT / "outputs", ROOT, RAM / "audio-inbox"]:
        if (root / name).is_file():
            return root / name
    raise MissingAudio(f"Supply {RAM / name}")


def store(folder, key, data, expected=None):
    token = sha256(data).hexdigest()
    if expected is not None and token != expected:
        raise ValueError(f"Wrong archived WAV for {key}")
    path = folder / (key + ".wav")
    if not path.exists():
        atomic_bytes(path, data)
    if digest(path) != token:
        raise ValueError(f"Changed WAV for {key}")
    freeze(path.with_suffix(".json"), dict(clip_id=key, audio_sha256=token))
    return token


def audio_folder(task):
    # Only disposable WAV copies go to tmpfs. Plans, answers, and vectors survive restarts.
    folder = RAM / "diffa-spoken-L31" / task / "audio"
    folder.mkdir(parents=True, exist_ok=True)
    link = BASE / task / "audio"
    link.parent.mkdir(parents=True, exist_ok=True)
    if not link.is_symlink():
        link.symlink_to(folder, target_is_directory=True)
    if link.resolve() != folder.resolve():
        raise ValueError("Unexpected audio location")
    return folder


def math_clip_ids(bank, styles):
    """Reproduce the original spoken v2 clip keys for archives of the audio directory."""
    from .azure import azure_ssml
    pairs = {}
    for q, item in bank.items():
        for style in styles:
            ssml = azure_ssml(mathif.prompt(item), style, kimi_spoken.VOICE, kimi_spoken.DEGREE)
            key = sha256(json.dumps([q, ssml]).encode()).hexdigest()
            pairs[key] = (q, style)
    return pairs


def math_audio(plan, extra=False):
    folder = audio_folder("mathif")
    styles = STYLES[2:] if extra else STYLES[:2]
    wanted = {(r["question_id"], r["style"]): r["clip"] for r in plan["records"] if r["style"] in styles}
    archived = {(q, s): h for q, _, s, h, _ in source("mathif")["clips"]}
    if not all((folder / (k + ".json")).is_file() and (folder / (k + ".wav")).is_file()
               for k in wanted.values()):
        name = MORE if extra else MATH
        seen = set()
        clip_ids = None
        with tarfile.open(archive(name), "r|gz", bufsize=1024*1024) as z:
            for item in z:
                if not item.isfile():
                    continue
                if not extra and item.name.startswith("outputs/mathif-release/"):
                    key = item.name[len("outputs/mathif-release/"):]
                    if key in mathif.HASHES:
                        data = z.extractfile(item).read()
                        if sha256(data).hexdigest() != mathif.HASHES[key]:
                            raise ValueError("Invalid MathIF release")
                        atomic_bytes(BASE / "mathif/release" / key, data)
                if not item.name.endswith(".wav"):
                    continue
                raw = z.extractfile(item).read()
                if extra and Path(item.name).parent.name == "audio":
                    if clip_ids is None:
                        clip_ids = math_clip_ids(plan["bank"], styles)
                    pair = clip_ids.get(Path(item.name).stem)
                elif extra:
                    pair = tuple(item.name[:-4].rsplit("/", 1))
                else:
                    # The source order is archived with the original bank. Check each hash too.
                    stem = Path(item.name).stem
                    index, style = stem.split("-azure-")
                    pair = (list(plan["bank"])[int(index[1:])], style)
                if pair in seen or pair not in wanted:
                    raise ValueError(f"Unexpected MathIF audio entry {item.name}")
                seen.add(pair)
                store(folder, wanted[pair], raw, None if extra else archived[pair])
        if seen != wanted.keys():
            raise ValueError(f"Incomplete {name}")
    index = [[q, s, digest(folder / (key + ".wav"))] for (q, s), key in wanted.items()]
    if extra:
        check_extra(index)
    elif {(q, s): h for q, s, h in index} != archived:
        raise ValueError("MathIF audio differs from the published inputs")
    print("Verified", len(index), "MathIF clips", *styles, flush=True)


def if_plan(task, bank, orders):
    run = BASE / task
    canonical_split(run, dict(benchmark=task, bank=bank))
    split = reasoning.read(run / "split.json")
    records = []
    for q in bank:
        for order in orders:
            for style in STYLES:
                r = dict(question_id=q, order=order, style=style, prompt=mathif.INSTRUCTION)
                records.append(dict(r, clip=row_id(r)))
    return dict(model="diffa", benchmark=task, placement="spoken", budget=1024, seed=42,
                styles=STYLES, bank=bank, records=records, reasoning_split=split,
                full_delivery=task == "mathif", layer=31, strength=1,
                method="divergence", schedule="all")


def prepare_math():
    plan = if_plan("mathif", source("mathif")["bank"], [""])
    split = plan["reasoning_split"]
    ids = [sorted(split[key]) for key in ("collection_ids", "test_ids")]
    if sha256(json.dumps(ids).encode()).hexdigest() != "6dc6bc9173a3b34146d13b8a4cc707a8dd48bd1a74669bae730312bd9dd70c9e":
        raise ValueError("Expected original 210/210 MathIF split")
    plan.update(data_revision=mathif.DATA_REV, code_revision=mathif.CODE_REV)
    math_audio(plan)
    if mathif.examples(BASE / "mathif/release") != plan["bank"]:
        raise ValueError("MathIF items differ from pinned release")
    freeze(BASE / "mathif/plan.json", plan)
    return plan


# Pin the complete original neutral response sets before subsetting to held-out prompts.
CONTROLS = {
    "ifeval": "792fa75a5b57eba5cb578d870b7fd11eb39e71fe42639108173477190490e9fa",
    "pbif": "5359c7ac22a5106edea1f3bba3d712e9d470b8994c0c92f086d5b87890ec95d6",
}


def controls(task):
    if task == "ifeval":
        files = ["spoken-ifeval-diffa2/results.jsonl", "diffa-spoken-ifeval-remaining33/scores.jsonl"]
    else:
        files = ["diffa-pbif-spoken-neutral-angry/deliveries.jsonl"]
    rows = []
    for file in files:
        for item in read_rows(ROOT / "outputs" / file):
            r = item.get("record", item)
            if r["style"] == "neutral":
                rows.append([r["question_id"], r.get("order", ""), item["response"]])
    if sha256(json.dumps(sorted(rows)).encode()).hexdigest() != CONTROLS[task]:
        raise ValueError(f"Archived {task} neutral responses changed")
    return {(q, o): a for q, o, a in rows}


def prepare_if(task):
    from .benchmarks import ifeval, pbif
    from .kimi_spoken_remaining import INDEX
    run = BASE / task
    ref = source(task)
    folder = audio_folder(task)
    previous = ROOT / "outputs/diffa-spoken-ifeval-remaining33"
    if task == "ifeval":
        bank = ifeval.examples(previous / "release")
        extra = reasoning.read(previous / "plan.json")["audio"]
        index = {k.replace("-", "/") + ".wav": h for k, h in extra.items()}
        if sha256(json.dumps(index, sort_keys=True).encode()).hexdigest() != INDEX:
            raise ValueError("Changed additional 33 IFEval prompts")
        for name in ifeval.CHECKSUMS:
            dest = Path("instruction_following_eval") / name
            atomic_bytes(run / "release" / dest, (previous / "release" / dest).read_bytes())
        orders = [""]
    else:
        for name, (_, checksum) in pbif.SOURCES.items():
            path = ROOT / "outputs/diffa-pbif-added-styles-rate0/upstream" / name
            if path.is_file() and digest(path) == checksum:
                atomic_bytes(run / "release" / name, path.read_bytes())
        bank = pbif.examples(run / "release")
        orders = list(pbif.ORDERS)
    if not all(bank[q] == item for q, item in ref["bank"].items()):
        raise ValueError("Spoken prompts differ from pinned release")
    plan = if_plan(task, bank, orders)
    test = set(plan["reasoning_split"]["test_ids"])
    plan["records"] = [r for r in plan["records"] if r["question_id"] not in test or r["style"] == "neutral"]
    plan["neutral_source_sha256"] = CONTROLS[task]
    answers = controls(task)
    freeze(run / "plan.json", plan)
    checksum = digest(run / "plan.json")
    expected = {(q, o, s): h for q, o, s, h, _ in ref["clips"]}
    positions = {q: i for i, q in enumerate(bank)}
    for r in plan["records"]:
        q, o, s = r["question_id"], r["order"], r["style"]
        h = expected.get((q, o, s))
        if task == "ifeval":
            if h is None:
                path = previous / "audio" / f"{q}-{s}.wav"
                h = extra[path.stem]
            else:
                directory = "jenny-terrified-ifeval/spoken" if s == "terrified" else "azure-spoken-ifeval"
                path = ROOT / "outputs" / directory / f"q{positions[q]:05d}-azure-{s}.wav"
        elif s in STYLES[:2]:
            i = 2 * positions[q] + orders.index(o)
            path = ROOT / "outputs/kimi-pbif-spoken-neutral-angry/audio" / f"q{i:05d}-azure-{s}.wav"
        else:
            path = ROOT / "outputs/diffa-pbif-spoken-added-emotions/audio" / f"{q}_{o}_{s}.wav"
        if not h:
            raise ValueError(f"Missing historical clip hash for {q}, {o}, {s}")
        store(folder, r["clip"], path.read_bytes(), h)
        if q in test:
            freeze(run / "natural/answers" / (row_id(r) + ".json"),
                   dict(record=r, plan_sha256=checksum, audio_sha256=h,
                        response=answers[q, o], neutral_source_sha256=CONTROLS[task]))
    return plan


def reasoning_plan(task, run, *, raw=False):
    from .benchmarks.written import half_split
    # The original DIFFA machine may already have the verified BBH release.
    if task in reasoning.CHOICES:
        module = import_module("v2.benchmarks." + task)
        name = module.TASK + ".json"
        for source_dir in ("diffa-bbh-mmlu-round2-written-512", "diffa-bbh-mmlu-written-512",
                           "kimi-written-reasoning-L22/" + task):
            for subdir in ("sources", "release"):
                src = ROOT / "outputs" / source_dir / subdir / name
                if src.is_file() and digest(src) == module.CHECKSUM:
                    atomic_bytes(run / "release" / name, src.read_bytes())
    with ZipFile(reasoning.BUNDLE) as z:
        bank, prompt, fit, test = reasoning.inputs(task, z, run / "release")
    if (fit, test) != half_split(bank) or any("answer" in bank[q] for q in fit):
        raise ValueError("Unexpected reasoning split")
    media = kimi_spoken.inputs(task, bank, prompt, fit + test, STYLES, raw=raw)
    plan = dict(benchmark=task, model="diffa", budget=512, seed=42, styles=STYLES, bank=bank,
                reasoning_split=dict(collection_ids=fit, test_ids=test),
                layer=31, strength=1, method="divergence", schedule="all", **media)
    return plan


def prepare_reasoning(task, *, archive_name="kimi-audio.tar.gz"):
    run = BASE / task
    folder = audio_folder(task)
    plan = reasoning_plan(task, run)
    # The Kimi backup contains WAV hashes and request metadata, never pickled objects.
    prefix = task + "/audio/"
    seen = {}
    loaded = set()
    verified = False
    with tarfile.open(archive(archive_name), "r|gz", bufsize=1024*1024) as tar:
        for item in tar:
            if not item.isfile():
                continue
            if item.name == task + "/plan.json":
                prior = json.load(tar.extractfile(item))
                if prior != dict(plan, model="kimi", layer=22, input_order="text-first"):
                    raise ValueError("Kimi task, question, split or audio request changed")
                verified = True
            if not item.name.startswith(prefix):
                continue
            key = Path(item.name).stem
            if key not in plan["requests"]:
                raise ValueError("Unexpected audio key")
            if item.name == prefix + key + ".json":
                rec = json.load(tar.extractfile(item))
                if key in seen or rec["clip_id"] != key:
                    raise ValueError("Invalid recording receipt")
                seen[key] = rec["audio_sha256"]
            elif item.name == prefix + key + ".wav":
                if key not in seen or key in loaded:
                    raise ValueError("Missing WAV receipt or duplicate input")
                store(folder, key, tar.extractfile(item).read(), seen[key])
                loaded.add(key)
    if not verified or seen.keys() != plan["requests"].keys() or loaded != seen.keys():
        raise ValueError("Incomplete Kimi reasoning recordings")
    freeze(run / "plan.json", plan)
    return plan


def prepare_other(task):
    if task in CONTROLS:
        return prepare_if(task)
    return prepare_reasoning(task)
