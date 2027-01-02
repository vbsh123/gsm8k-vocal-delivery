"""Question audio for the Kimi reasoning runner. No transcripts in the model prompt."""
from hashlib import sha256
import json
import os
import re

from . import azure, recordings
from .complete_reasoning import MULTI, TEMP, TRACK

TASKS = (MULTI, "gsm8k", TRACK, TEMP)
VOICE = "en-US-JennyNeural"
DEGREE = 1.5


def transcript(task, question):
    if task == "gsm8k":
        return question
    if task == MULTI:
        # Azure may silently skip raw punctuation. Preserve precedence and unary signs.
        tokens = re.findall(r"[0-9]+|[()+*=\-]", question)
        if "".join(tokens) != "".join(question.split()) or tokens[-1:] != ["="]:
            raise ValueError(f"Unsupported Multistep expression {question!r}")
        names = {"(": "open parenthesis", ")": "close parenthesis",
                 "+": "plus", "*": "times", "=": "equals", "-": "minus"}
        words = []
        for i, token in enumerate(tokens):
            if token == "-" and (i == 0 or tokens[i-1] in ("(", "+", "-", "*")):
                words.append("negative")
            else:
                words.append(names.get(token, token))
        return " ".join(words)
    if task in (TRACK, TEMP):
        stem, options = question.rsplit("\nOptions:\n", 1)
        choices = options.splitlines()
        letters = "ABC" if task == TRACK else "ABCD"
        lines = [stem, "Options:"]
        for label, choice in zip(letters, choices, strict=True):
            prefix = f"({label}) "
            if not choice.startswith(prefix) or not choice[len(prefix):].strip():
                raise ValueError(f"Unexpected option {choice!r}")
            lines.append(f"Option {label}: {choice[len(prefix):]}")
        return "\n".join(lines)
    raise ValueError("No verified spoken protocol for " + task)


def inputs(task, bank, instruction, ids, styles, *, raw=False):
    if task not in TASKS or instruction.count("problem below.") != 1:
        raise ValueError("Unsupported spoken task or instruction")
    prompt = instruction.replace("problem below.", "problem in the audio.")
    requests, records = {}, []
    for q in ids:
        question = bank[q]["question"]
        text = question if raw else transcript(task, question)
        for style in styles:
            ssml = azure.azure_ssml(text, style, VOICE, DEGREE)
            key = sha256(json.dumps([q, ssml]).encode()).hexdigest()
            requests[key] = dict(text=text, style=style, ssml=ssml, audio_id=q)
            records.append(dict(question_id=q, order="", style=style, clip=key, prompt=prompt))
    return dict(placement="spoken", requests=requests, records=records, voice=VOICE,
                intensity=DEGREE, rate_offset=0)


def preflight(run, plan):
    receipts = {p.stem for p in (run / "audio").glob("*.json")}
    pending = [r for k, r in plan["requests"].items() if k not in receipts]
    print(plan["benchmark"], len(pending), "new WAVs,", sum(len(r["text"]) for r in pending),
          "transcript characters")
    if pending and not all(os.environ.get(k) for k in ("AZURE_SPEECH_REGION", "AZURE_SPEECH_KEY")):
        raise SystemExit("Export AZURE_SPEECH_REGION and AZURE_SPEECH_KEY on the Kimi host before start.")


def materialize(run, plan, emotion, stop=None):
    # Prepare only the current pair of styles. Reuse neutral across all four vectors.
    requests = [(k, r) for k, r in plan["requests"].items()
                if r["style"] in ("neutral", emotion)]
    for i in range(0, len(requests), 20):
        if stop is not None and stop.is_set():
            return
        batch = dict(requests[i:i+20])
        recordings.audio(run, {"placement": "spoken", "requests": batch})
        print(plan["benchmark"], emotion, f"{i+len(batch)}/{len(requests)} WAVs ready", flush=True)
