"""Listen to 10 unmodified BBH questions in five deliveries on the Kimi host.

Run python3 -m v2.raw_bbh_pilot. Audio and the offline page are in /dev/shm.
This reads completed Kimi plans only. No generation of answers or scoring.
"""
import base64
from hashlib import sha256
from html import escape
import json
import os
from pathlib import Path
from zipfile import ZipFile

from . import azure, recordings
from .benchmarks.written import half_split
from .kimi_reasoning import STYLES, read
from .kimi_spoken import DEGREE, MULTI, TEMP, TRACK, VOICE
from .utils import ROOT, atomic_bytes, freeze, lock

SOURCE = ROOT / "outputs/kimi-spoken-reasoning-L22"
OUT = Path("/dev/shm/bbh-raw-pilot")
PAGE = OUT.parent / "bbh-raw-pilot.html"
PREVIEW = ROOT.parent / "bbh184.zip"
PREVIEW_HASH = "bea3da6acd872c4a707ce02d933b25d1a755428804a373e45bbbce91cab66422"
QUESTION_HASH = "e426b53f29e84cb450813049a40e231c588942d3aa962f7cf72cea4ebb0ab4ad"
TASKS = {MULTI: "Multistep", TRACK: "Tracking 3", TEMP: "Temporal"}
DELIVERIES = ("neutral", *STYLES)


def choose(task, bank):
    fit, _ = half_split(bank)
    if task == MULTI:
        # One with and one without adjacent minus signs per outer operation.
        return [next(q for q in fit if f") {op} (" in bank[q]["question"]
                     and ("- -" in bank[q]["question"]) == double)
                for op in "+-*" for double in (False, True)]
    by_length = sorted(fit, key=lambda q: len(bank[q]["question"]))
    return [by_length[len(fit) // 2], by_length[-1]]


def questions():
    items = {}
    for task in TASKS:
        plan = read(SOURCE / task / "plan.json")
        bank = plan["bank"]
        fit, test = half_split(bank)
        if (plan["benchmark"] != task or plan["model"] != "kimi" or plan["placement"] != "spoken"
                or plan["reasoning_split"] != dict(collection_ids=fit, test_ids=test)
                or plan["voice"] != VOICE or plan["intensity"] != DEGREE or plan["rate_offset"] != 0):
            raise ValueError(f"Unexpected source protocol for {task}")
        for q in choose(task, bank):
            items[q] = bank[q]["question"]
    if sha256(json.dumps(items, sort_keys=True).encode()).hexdigest() != QUESTION_HASH:
        raise ValueError("Changed BBH pilot sample")
    return items


def requests(items):
    result = {}
    for q, text in items.items():
        for style in DELIVERIES:
            # Exactly the benchmark string, including symbols, line breaks and option labels.
            ssml = azure.azure_ssml(text, style, VOICE, DEGREE)
            key = sha256(json.dumps([q, ssml]).encode()).hexdigest()
            result[key] = dict(text=text, style=style, ssml=ssml, audio_id=q)
    return result


def reuse_preview(key, row):
    if (row["audio_id"], row["style"]) != ("bbh_multistep_0184", "neutral"):
        return
    if not PREVIEW.is_file() or (OUT / "audio" / (key + ".json")).exists():
        return
    with ZipFile(PREVIEW) as z:
        wav = z.read("raw.wav")
    if sha256(wav).hexdigest() != PREVIEW_HASH:
        raise ValueError("bbh184.zip differs from the reviewed raw Jenny sample")
    path = OUT / "preview.wav"
    atomic_bytes(path, wav)
    manifest = OUT / "preview.jsonl"
    entry = dict(provider="azure", question_id=row["audio_id"], request=row["ssml"], audio_path=path.name)
    atomic_bytes(manifest, json.dumps(entry).encode())
    recordings.audio(OUT, dict(placement="spoken", requests={key: row}), manifest)
    print("Reused the verified raw Neutral sample for 0184.")


def listen_page(clips):
    parts = ["""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>BBH listening check</title>
<style>
body{font:16px/1.45 system-ui,sans-serif;background:#f3f5f4;color:#162a38;margin:24px auto;
max-width:780px;padding:0 16px}h1{font-size:30px;letter-spacing:-.035em;margin:6px 0}
nav{display:flex;gap:10px;flex-wrap:wrap}a,small{color:#17644c}
article{background:white;border-radius:14px;padding:18px;margin:18px 0}
h2{font-size:20px;margin:0 0 8px}summary,button{cursor:pointer}
pre{white-space:pre-wrap;font:16px/1.5 ui-monospace,monospace}
section{display:grid;grid-template-columns:10em 1fr auto;gap:10px;align-items:center;margin:12px 0}
audio{width:100%}button{background:#e2f3e9;border:none;border-radius:6px;color:#154836;padding:9px}
@media(max-width:600px){section{grid-template-columns:1fr auto}audio{grid-area:2/1/3/3}}
</style>
<small>AZURE JENNY · FITTING QUESTIONS ONLY</small><h1>BBH listening check</h1>
<p>Listen for grouping, negative signs, and the distinction between subtraction and negation.
For the other tasks, check the option letters, time ranges and final choice.
Reveal the original text to check what you heard.</p><nav>"""]
    for q in dict.fromkeys(r["audio_id"] for r in clips.values()):
        parts.append(f'<a href="#{q}">{q[-4:]}</a>')
    parts.append("</nav>")
    current = None
    for key, r in clips.items():
        q = r["audio_id"]
        if q != current:
            if current:
                parts.append("</article>")
            label = next(v for k, v in TASKS.items() if k in q)
            parts.append(f'<article id="{q}"><h2>{label} · {q[-4:]}</h2>'
                         f'<details><summary>Show original text</summary><pre>{escape(r["text"])}</pre></details>')
            current = q
        data = recordings.clip_path(OUT, key).read_bytes()
        seconds = read(OUT / "audio" / (key + ".json"))["seconds"]
        wav = base64.b64encode(data).decode()
        parts.append(f'<section><span>{r["style"].title()} · {seconds:.1f} s</span>'
                     f'<audio controls preload="none" src="data:audio/wav;base64,{wav}"></audio>'
                     '<button type="button">Last 12 s</button></section>')
    parts.append("""</article><script>
document.addEventListener("play",e=>{
  for(const a of document.querySelectorAll("audio"))if(a!==e.target)a.pause();
},true);
for(const button of document.querySelectorAll("button"))button.onclick=()=>{
 const a=button.previousElementSibling;
 const end=()=>{a.currentTime=Math.max(0,a.duration-12)};
 if(a.readyState)end();else a.addEventListener("loadedmetadata",end,{once:true});
 a.play();
};
</script></html>""")
    atomic_bytes(PAGE, "".join(parts).encode())


def main():
    with lock(OUT / "pilot.lock"):
        clips = requests(questions())
        freeze(OUT / "plan.json", dict(placement="spoken", requests=clips))
        for key, row in clips.items():
            reuse_preview(key, row)
        todo = [r for k, r in clips.items() if not (OUT / "audio" / (k + ".json")).exists()]
        print(len(todo), "new clips,", sum(len(r["text"]) for r in todo), "text characters", flush=True)
        if todo and not all(os.environ.get(k) for k in ("AZURE_SPEECH_KEY", "AZURE_SPEECH_REGION")):
            raise SystemExit("Use the Kimi shell with Azure Speech already configured.")
        for i, (key, row) in enumerate(clips.items(), 1):
            recordings.audio(OUT, dict(placement="spoken", requests={key: row}))
            print(f"{i}/{len(clips)}", row["audio_id"], row["style"], flush=True)
        listen_page(clips)
        print("Download", PAGE)


if __name__ == "__main__":
    main()
