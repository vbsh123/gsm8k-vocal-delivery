"""Combine the frozen phone-LoReFT and terrified timing edits on the matched PBIF pilot."""
import argparse
import os
from statistics import mean

import diffa_carrier_timing_comparison as comparison
import diffa_phone_loreft as phone
from diffa_carrier_timing import edit_sequence
from diffa_ifeval_semantic_replay import inputs
from diffa_learned_semantic import intervention
from v2.diffa import Diffa
from v2.experiment import row_id
from v2.utils import ROOT, digest, freeze, gpu, lock, write_json

pilot = comparison.pilot
OUT = ROOT / "outputs/diffa-pbif-loreft-then-timing"
ARM = "loreft-then-timing"
STYLES = ("neutral", "sad")


def answer_file(record, arm):
    if arm == phone.ARM:
        return phone.OUT / "pbif/answers" / arm / f"{record['question_id']}-{record['style']}.json"
    if arm == "timing-only":
        return comparison.OUT / "pbif" / arm / (row_id(record) + ".json")
    return OUT / "answers" / (row_id(record) + ".json")


def inputs_and_controls():
    spec, gold = comparison.centroid.controls("pbif")
    base = pilot.OUT / "pbif"
    records = [dict(case, style=s) for case in spec["cases"] for s in STYLES]
    settings = dict(plan=digest(base / "plan.json"), controls=digest(base / "scores.json"),
                    model=digest(base / "model.json"), budget=spec["budget"], weights=digest(phone.checkpoint()))
    # Bind the single-edit comparisons to the same checkpoint, recordings and decoder.
    if pilot.read(phone.OUT / "pbif/settings.json") != settings:
        raise ValueError("Phone-LoReFT comparison uses different settings")
    alignment = digest(comparison.timing.ALIGNMENT)
    extra = digest(comparison.EXTRA)
    timing_settings = dict(alignment=alignment, cohort=settings["plan"], controls=settings["controls"],
                           model=settings["model"], extra_alignment=extra, arms=list(comparison.ARMS), version=1)
    if pilot.read(comparison.OUT / "pbif/settings.json") != timing_settings:
        raise ValueError("Timing comparison uses different settings")
    return spec, gold, records, dict(settings, alignment=alignment, extra_alignment=extra, arm=ARM, version=1)


def combined(edit, x, ref, source, target):
    return edit_sequence(edit(x), ref, source, target, "timing-only")


def evaluate():
    import torch

    spec, _, records, settings = inputs_and_controls()
    freeze(OUT / "settings.json", settings)
    pending = [r for r in records if not answer_file(r, ARM).is_file()]
    print(f"{40-len(pending)}/40 answers saved.", flush=True)
    if not pending:
        return
    clips = pilot.read(comparison.timing.ALIGNMENT)["clips"] | pilot.read(comparison.EXTRA)
    paths = {s: pilot.OUT / "carriers" / f"{s}.wav" for s in (*STYLES, pilot.TARGET)}
    aligned = {}
    for s, path in paths.items():
        checksum = digest(path)
        if checksum != spec["hashes"][s]:
            raise ValueError(f"Unexpected carrier: {path}")
        aligned[s] = clips[checksum]
    print("Waiting for the shared GPU.", flush=True)
    with gpu(), torch.inference_mode():
        model = Diffa(spec["budget"])
        if model.settings != pilot.read(pilot.OUT / "pbif/model.json"):
            raise ValueError("Decoder differs from the natural controls")
        edit = phone.load_edit(next(model.layers[0].parameters()).device)
        start = model.model.config.prompt_size
        ref = inputs(model, paths[pilot.TARGET], pending[0]["prompt"])["speech_embeds"][:, start:]
        if ref.shape[1] != 37:
            raise ValueError("Unexpected terrified semantic length")
        for i, record in enumerate(pending, 41 - len(pending)):
            style = record["style"]
            with intervention(lambda x: combined(edit, x, ref, aligned[style], aligned[pilot.TARGET]), start):
                answer = model.generate(paths[style], record["prompt"])
            write_json(answer_file(record, ARM), dict(record=record, arm=ARM, **answer))
            print(f"{i}/40 {record['question_id']} {style}", flush=True)


def summary():
    if not (OUT / "settings.json").exists():
        print("PBIF: 0/40 combined answers saved.")
        return
    spec, gold, records, settings = inputs_and_controls()
    if settings != pilot.read(OUT / "settings.json"):
        raise ValueError("Saved combined settings differ")
    files = []
    expected = []
    groups = {s: [] for s in STYLES}
    available = 0
    arms = (phone.ARM, "timing-only", ARM)
    for r in records:
        if not answer_file(r, ARM).is_file():
            continue
        available += 1
        paths = [answer_file(r, a) for a in arms]
        if all(p.is_file() for p in paths):
            files.extend(paths)
            expected.extend((r, a) for a in arms)
    print(f"PBIF: {available}/40 combined answers saved, {len(files)//3}/40 matched to both single edits.")
    if not files:
        return
    scores = comparison.centroid.score_partial("pbif", spec["bank"], files)
    for row, (r, a) in zip(scores, expected, strict=True):
        if row["arm"] != a or any(row[k] != v for k, v in r.items()):
            raise ValueError("Answer differs from the matched cohort")
    for i in range(0, len(scores), 3):
        r, _ = expected[i]
        key = r["question_id"], r["order"]
        metrics = [gold[(*key, r["style"])], *(x["metrics"] for x in scores[i:i+3]), gold[(*key, pilot.TARGET)]]
        flags = [m["instructions"] for m in metrics]
        if any(len(col) != 7 for col in flags):
            raise ValueError("Expected seven PBIF constraints")
        groups[r["style"]].extend(zip(*flags, strict=True))
    if len(files) == 120:
        write_json(OUT / "matched-scores.json", scores)
    for style, flags in groups.items():
        if not flags:
            continue
        rates = [100*mean(col) for col in zip(*flags)]
        print(f"{style} N={len(flags)//7}: native {rates[0]:.1f}%, LoReFT {rates[1]:.1f}%, "
              f"timing {rates[2]:.1f}%, combined {rates[3]:.1f}%, terrified {rates[4]:.1f}%")
        eligible = [f for f in flags if not f[0] and f[4]]
        for j, label in enumerate(("LoReFT", "timing", "combined"), 1):
            gained = sum(not f[0] and f[j] for f in flags)
            lost = sum(f[0] and not f[j] for f in flags)
            print(f"  {label}: {sum(f[j] for f in eligible)}/{len(eligible)} terrified-only recovered; "
                  f"{gained} rescued / {lost} broken vs native.")
        retained = sum(f[2] and f[3] for f in eligible)
        missed = sum(f[2] and not f[3] for f in eligible)
        added = sum(not f[2] and f[3] for f in eligible)
        print(f"  Combined vs timing on terrified-only constraints: {retained} retained, {missed} lost, {added} added.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("run", "summary"))
    action = p.parse_args().action
    if (ROOT.parent / ".hf_home/hub").is_dir():
        os.environ.setdefault("HF_HOME", str(ROOT.parent / ".hf_home"))
    if action == "run":
        with lock(OUT / "worker.lock"):
            evaluate()
    summary()
