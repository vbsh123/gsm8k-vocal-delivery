"""Retiming and mean matching on both pre-L0 streams of the frozen PBIF carrier pilot."""
import argparse
import os
from statistics import mean

import torch
import torch.nn.functional as F

import diffa_pbif_retimed_centroid as prior
from diffa_ifeval_semantic_replay import inputs
from diffa_learned_semantic import intervention
from run_queues.diffa_global_priority import global_priority
from v2.diffa import Diffa
from v2.experiment import row_id
from v2.utils import ROOT, digest, freeze, gpu, lock, write_json

OUT = ROOT / "outputs/diffa-pbif-joint-retiming"
ARM = "two-connectors-timing-then-centroid-x1"
pilot = prior.pilot
timing = prior.comparison.timing


def capture(model, wav, prompt):
    frames = []

    def observe(module, args, output):
        frames.append((int(output.output_lengths.item()), output.hidden_states))

    with model.model.whisper_model.register_forward_hook(observe):
        speech = inputs(model, wav, prompt)["speech_embeds"]
    if len(frames) != 1:
        raise ValueError("Expected one native Whisper encoding of the carrier.")
    length, layers = frames[0]
    return speech, length, layers


def warp_frames(layers, selected, length, target_length, clip, target_clip):
    # Acoustic queries have no time grid. Warp only the valid encoder frames they attend to.
    edited = list(layers)
    for i in selected:
        x = layers[i]
        if x.shape[0] != 1 or not 0 < length <= x.shape[1] or target_length <= 0:
            raise ValueError("Invalid Whisper frame lengths for this carrier.")
        grid = x[:, :1].expand(-1, target_length, -1)
        valid = timing.edit_sequence(x[:, :length], grid, clip, target_clip, "timing-only")
        edited[i] = torch.cat((valid, x[:, length:]), dim=1)
    return tuple(edited)


def similarity(x, y):
    return dict(pooled=float(F.cosine_similarity(x.float().mean(1), y.float().mean(1)).item()),
                matched_query=float(F.cosine_similarity(x.float(), y.float(), dim=-1).mean()))


def prepare_edits(model, paths, clips, prompt):
    ref, target_length, _ = capture(model, paths[pilot.TARGET], prompt)
    count = model.model.config.prompt_size
    acoustic_ref, semantic_ref = ref[:, :count], ref[:, count:]
    semantic_mean = torch.load(prior.centroid.OUT / "target.pt", map_location=ref.device,
                               weights_only=True)
    acoustic_mean = acoustic_ref.float().mean(1, keepdim=True)
    connector = model.model.acoustic_connector
    edits, diagnostics = {}, {}
    for style in prior.STYLES:
        native, length, layers = capture(model, paths[style], prompt)
        warped = warp_frames(layers, connector.target_layer_ids, length, target_length,
                             clips[style], clips[pilot.TARGET])
        retimed = connector(warped)
        if retimed.shape != acoustic_ref.shape:
            raise ValueError("Acoustic query block differs from reference.")
        acoustic = prior.centroid.shift_mean(retimed, acoustic_mean)
        semantic = prior.retime_then_shift(native[:, count:], ref=semantic_ref, target_mean=semantic_mean,
                                           source_clip=clips[style], target_clip=clips[pilot.TARGET])
        edits[style] = torch.cat((acoustic, semantic), dim=1)
        diagnostics[style] = dict(source_frames=length, target_frames=target_length,
                                  acoustic_queries=count, native=similarity(native[:, :count], acoustic_ref),
                                  retimed=similarity(retimed, acoustic_ref), joint=similarity(acoustic, acoustic_ref))
    write_json(OUT / "acoustic-cosines.json", diagnostics)
    return edits


def run():
    spec, _, records, settings = prior.load_cases()
    if pilot.read(prior.OUT / "settings.json") != settings:
        raise ValueError("Previous semantic-only pilot settings differ.")
    paths = {s: pilot.OUT / "carriers" / (s + ".wav") for s in (*prior.STYLES, pilot.TARGET)}
    bounds = pilot.read(timing.ALIGNMENT)["clips"] | pilot.read(prior.comparison.EXTRA)
    clips = {}
    for style, path in paths.items():
        if digest(path) != spec["hashes"][style]:
            raise ValueError(f"Unexpected carrier: {path}")
        clips[style] = bounds[spec["hashes"][style]]
    for style in prior.STYLES:
        timing.correspondences(clips[style], clips[pilot.TARGET])
    freeze(OUT / "settings.json", dict(arm=ARM, previous=settings, version=1))
    pending = []
    for r in records:
        control = pilot.read(prior.files(r)[-1])
        if control["record"] != r or control["arm"] != prior.ARM:
            raise ValueError("Missing matching semantic-only control.")
        path = OUT / "answers" / (row_id(r) + ".json")
        if path.is_file():
            saved = pilot.read(path)
            if saved["record"] != r or saved["arm"] != ARM:
                raise ValueError(f"Incompatible answer: {path}")
        else:
            pending.append((r, path))
    print(f"{len(pending)}/40 joint generations pending.", flush=True)
    if not pending:
        return
    with global_priority(), gpu(), torch.inference_mode():
        model = Diffa(spec["budget"])
        if model.settings != pilot.read(pilot.OUT / "pbif/model.json"):
            raise ValueError("Decoder differs from the frozen pilot.")
        edits = prepare_edits(model, paths, clips, pending[0][0]["prompt"])
        for i, (r, path) in enumerate(pending, 41 - len(pending)):
            style = r["style"]
            # A zero prefix replaces the entire speech block at the native decoder call.
            with intervention(lambda x: edits[style], 0):
                answer = model.generate(paths[style], r["prompt"])
            write_json(path, dict(record=r, arm=ARM, **answer))
            print(f"{i}/40 {r['question_id']} {style}", flush=True)


def summary():
    paths = sorted((OUT / "answers").glob("*.json"))
    print(f"PBIF joint acoustic + semantic: {len(paths)}/40 answers.")
    if not paths:
        return
    spec, gold, records, _ = prior.load_cases()
    cases = {row_id(r): r for r in records}
    pairs = []
    for path in paths:
        pairs.extend([prior.files(cases[path.stem])[-1], path])
    scores = prior.centroid.score_partial("pbif", spec["bank"], pairs)
    groups = {s: [] for s in prior.STYLES}
    for path, a, b in zip(paths, scores[::2], scores[1::2], strict=True):
        r = cases[path.stem]
        if (a["arm"], b["arm"]) != (prior.ARM, ARM) or any(
            row[k] != r[k] for row in (a, b) for k in ("question_id", "order", "style")
        ):
            raise ValueError("Unmatched paired result.")
        key = (r["question_id"], r["order"])
        cols = (gold[(*key, r["style"])], a["metrics"], b["metrics"], gold[(*key, pilot.TARGET)])
        flags = [col["instructions"] for col in cols]
        if any(len(col) != 7 for col in flags):
            raise ValueError("Expected seven PBIF constraints.")
        groups[r["style"]].extend(zip(*flags, strict=True))
    for style, flags in groups.items():
        if flags:
            native, semantic, joint, terrified = [100 * mean(col) for col in zip(*flags)]
            wins = sum(j and not s for _, s, j, _ in flags)
            losses = sum(s and not j for _, s, j, _ in flags)
            eligible = [f for f in flags if not f[0] and f[3]]
            print(f"{style} N={len(flags)//7}: native {native:.1f}%, semantic-only {semantic:.1f}%, "
                  f"joint {joint:.1f}%, natural terrified {terrified:.1f}%. Joint vs semantic-only "
                  f"{wins} rescued / {losses} broken. Terrified-only recovered "
                  f"{sum(f[2] for f in eligible)}/{len(eligible)} joint, "
                  f"{sum(f[1] for f in eligible)}/{len(eligible)} semantic-only.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("start", "run", "summary"))
    action = parser.parse_args().action
    if (ROOT.parent / ".hf_home/hub").is_dir():
        os.environ.setdefault("HF_HOME", str(ROOT.parent / ".hf_home"))
    if action == "start":
        from diffa_multiarith_angry_gap import start

        start(OUT, __file__, "Priority PBIF joint retiming")
    else:
        if action == "run":
            with lock(OUT / "worker.lock"):
                run()
        summary()
