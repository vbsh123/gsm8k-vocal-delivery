"""Export small listening samples from Kimi. Read only, no inference or TTS."""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile

from . import raw_bbh_pilot as pilot
from . import kimi_spoken
from .recordings import clip_path
from .utils import ROOT, lock
from .benchmarks.mathif import prompt

TARGET = Path("/dev/shm/spoken-samples.zip")
MATH = ("aime_single/aime-single-14", "gsm8k_triple/gsm8k-triple-79",
        "math500_triple/math500-triple-19")


def cases():
    for task in kimi_spoken.TASKS:
        run = pilot.SOURCE / task
        plan = pilot.read(run / "plan.json")
        fit = plan["reasoning_split"]["collection_ids"]
        if task == "gsm8k":
            ordered = sorted(fit, key=lambda q: len(plan["bank"][q]["question"]))
            selected = [ordered[len(ordered)//2], ordered[9*len(ordered)//10]]
        else:
            selected = pilot.choose(task, plan["bank"])
        for q in selected:
            if q not in fit:
                raise ValueError("Expected fitting prompt")
            text = plan["bank"][q]["question"]
            for r in plan["records"]:
                if r["question_id"] != q:
                    continue
                req = plan["requests"][r["clip"]]
                if (req["style"] != r["style"] or req["audio_id"] != q
                        or req["text"] != kimi_spoken.transcript(task, text)):
                    raise ValueError("Changed spoken request")
                yield task, q, text, r["prompt"], req, "run", clip_path(run, r["clip"])
                if task != "gsm8k":
                    for key, raw in pilot.requests({q: text}).items():
                        if raw["style"] == r["style"] and (pilot.OUT / "audio" / (key+".json")).exists():
                            yield task, q, text, r["prompt"], raw, "raw", clip_path(pilot.OUT, key)

    collected = set()
    for folder in ("kimi-spoken-missing-emotions-1024", "kimi-spoken-2048"):
        run = ROOT / "outputs/v2" / folder / "mathif"
        if not (run / "plan.json").is_file():
            continue
        plan = pilot.read(run / "plan.json")
        for r in plan["records"]:
            q, style = r["question_id"], r["style"]
            if q not in MATH or (q, style) in collected:
                continue
            clip = run / "audio" / (r["clip"]+".wav")
            if clip.is_file():
                text = prompt(plan["bank"][q])
                yield "mathif", q, text, r["prompt"], dict(style=style, text=text), "run", clip
                collected.add((q, style))


def export(target):
    rows = []
    with NamedTemporaryFile(dir=target.parent, delete=False) as tmp:
        name = Path(tmp.name)
    try:
        with ZipFile(name, "w") as z:
            for task, q, original, instruction, req, version, clip in cases():
                data = clip.read_bytes()
                member = f"{len(rows):03}.wav"
                z.writestr(member, data)
                rows.append(dict(task=task, q=q, original=original, instruction=instruction,
                                 text=req["text"], style=req["style"], version=version,
                                 file=member, sha256=sha256(data).hexdigest()))
            z.writestr("samples.json", json.dumps(rows, ensure_ascii=False))
        name.replace(target)
    finally:
        name.unlink(missing_ok=True)
    print(len(rows), "clips including", sum(r["version"]=="raw" for r in rows), "raw previews")
    print("Download", target)


if __name__=="__main__":
    with lock(TARGET.with_suffix(".lock")):
        export(TARGET)
