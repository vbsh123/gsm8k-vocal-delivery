"""Listen to Aria and Davis on the original written instruction. No model inference."""
from base64 import b64encode
from html import escape
from io import BytesIO
import os
from pathlib import Path
import wave

from . import azure
from .examples import CARRIER
from .repeat_carrier import pcm_hash
from .utils import ROOT, atomic_bytes, digest, freeze, lock

VOICES = ("Aria", "Davis")
STYLES = ("neutral", "angry", "happy", "sad", "terrified")
PAGE = ROOT.parent / "aria-davis.html"
OUT = ROOT / "outputs/aria-davis-preview"


def page(rows):
    cards = []
    for style in STYLES:
        cells = []
        for voice in VOICES:
            name = f"{voice} · {style.title()}"
            data, seconds = rows[voice, style]
            src = "data:audio/wav;base64," + b64encode(data).decode("ascii")
            cells.append(f'<div><button aria-label="Play {name}" data-label="{name}">'
                         f'<span>▶</span> {voice} <small>{seconds:.2f} s</small></button>'
                         f'<audio preload="metadata" src="{src}"></audio>'
                         f'<a download="{voice}-{style}.wav" aria-label="Save {name}">WAV ↓</a></div>')
        cards.append(f'<section><h2>{style.title()}</h2>{"".join(cells)}</section>')
    return """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Aria and Davis · Listening preview</title>
<style>
*{box-sizing:border-box}body{background:#f7f6f1;color:#172f37;max-width:820px;
margin:auto;padding:clamp(14px,4vw,38px);font:16px system-ui}
header{font-size:.8rem;letter-spacing:.1em;text-transform:uppercase;color:#35635c}
h1{font:normal clamp(27px,4.6vw,39px)/1.15 Georgia,serif;margin:16px 0}
p{line-height:1.5;color:#496169}section{display:grid;grid-template-columns:1fr 2fr 2fr;
align-items:center;gap:12px;padding:13px 0;border-top:1px solid #cbd5cf}
h2{font-size:1rem;margin:0}div{display:flex;align-items:center;gap:8px}
button{background:white;color:#143d39;border:1px solid #c1d1cc;padding:12px;
border-radius:9px;font:600 1rem system-ui;cursor:pointer;flex:1;text-align:left}
button:hover{border-color:#1a6258}button.on{background:#125951;color:white}
small{font-weight:400;float:right}a{color:#2a665e;font-size:12px;text-decoration:none}
@media(max-width:640px){section{grid-template-columns:1fr 1fr;gap:8px}
h2{grid-column:1/-1}div{display:block}button{width:100%;padding:11px 7px;font-size:14px}
a{display:block;padding-top:6px}small{float:none;margin-left:3px}}
</style><header>Azure Speech · Written task</header>
<h1>“""" + escape(CARRIER) + """”</h1>
<p>Choose a voice to listen. Switching voices stops the previous clip.
Emotional styles use intensity 1.5. All clips use the default speaking rate.</p>
<main>""" + "".join(cards) + """</main><p role="status"></p>
<script>
const buttons=[...document.querySelectorAll('button')];
const msg=document.querySelector('[role=status]');
for (const b of buttons){
 const sound=b.nextElementSibling;
 sound.nextElementSibling.href=sound.src;
 function mark(on){
  b.classList.toggle('on',on);
  b.querySelector('span').textContent=on?'Ⅱ':'▶';
  b.setAttribute('aria-label',(on?'Pause ':'Play ')+b.dataset.label);
 }
 sound.onplaying=()=>mark(true);
 sound.onpause=sound.onended=()=>mark(false);
 b.onclick=async()=>{
  msg.textContent='';
  if(!sound.paused){sound.pause();return}
  for(const other of buttons) if(other!==b){
   const a=other.nextElementSibling;a.pause();a.currentTime=0;
  }
  try{await sound.play()}catch(e){if(e.name!=='AbortError')msg.textContent='Try the WAV download instead.'}
 };
}
</script></html>"""


def run(out=OUT, target=PAGE):
    if not all(os.getenv(k) for k in ("AZURE_SPEECH_KEY", "AZURE_SPEECH_REGION")):
        raise SystemExit("Run in the shell with Azure Speech configured.")
    with lock(out / "preview.lock"):
        requests = {(v,s): azure.azure_ssml(CARRIER, s, f"en-US-{v}Neural", 1.5)
                    for s in STYLES for v in VOICES}
        freeze(out / "plan.json", dict(region=os.environ["AZURE_SPEECH_REGION"],
               requests={f"{v}-{s}": req for (v,s),req in requests.items()}))
        rows, hashes = {}, {}
        for (v,s),req in requests.items():
            path = out / f"{v}-{s}.wav"
            data = path.read_bytes() if path.exists() else azure.synthesize(req)
            pcm = pcm_hash(data)
            with wave.open(BytesIO(data)) as stream:
                seconds = stream.getnframes()/stream.getframerate()
            if not path.exists():
                atomic_bytes(path, data)
            freeze(path.with_suffix(".json"), dict(pcm=pcm, sha256=digest(path), seconds=seconds))
            if pcm in hashes:
                print("Warning: identical audio", hashes[pcm], path.name, flush=True)
            hashes[pcm] = path.name
            rows[v,s] = data,seconds
            print(f"{len(rows)}/10 {v} {s} {seconds:.2f} s", flush=True)
        atomic_bytes(target, page(rows).encode())
        print("Download", target)


if __name__ == "__main__":
    run()
