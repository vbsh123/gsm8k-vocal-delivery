"""Fit uncentered angry-minus-neutral semantic SVD on Phi and test centroid steering."""

import argparse
import json
import os
from statistics import median

import torch

import diffa_angry_subspace as prior
from v2.utils import ROOT, digest, freeze, gpu, lock, write_json

OUT = ROOT / "outputs/diffa-ifeval-angry-paired-svd"
DONORS = prior.gap.DATA / "angry-centroid-donors.json"
MAX_RANK = 3  # Match the prior fit's candidates and rank-selection rule.


def fit_pairs(angry, neutral):
    if angry.ndim != 2 or angry.shape != neutral.shape:
        raise ValueError("Expected two matched question-by-feature matrices")
    delta = angry.double() - neutral.double()
    if not delta.isfinite().all():
        raise ValueError("Nonfinite paired difference")
    _, s, vh = torch.linalg.svd(delta, full_matrices=False)
    rank = min(MAX_RANK, int((s > s[0] * 1e-8).sum()))
    if rank == 0:
        raise ValueError("All angry-neutral differences are zero")
    energy = s.square() / s.square().sum()
    return vh[:rank].T.float().contiguous(), angry.double().mean(0).float(), energy.tolist()


def donor_distances(start, angry, count, basis, center):
    moved = prior.move(start, count, basis, center)

    def coords(speech):
        return speech[0, count:].double().mean(0).cpu() @ basis.double().cpu()

    target = coords(angry)
    before = float((coords(start) - target).norm())
    after = float((coords(moved) - target).norm())
    return dict(before=before, after=after, reduction=before - after)


def prepare():
    manifest, pilot, cases, selection, ids = prior.setup()
    donors = json.loads(DONORS.read_text())["angry"]
    if set(donors) != {r["id"] for r in cases}:
        raise ValueError("Donor manifest differs from the frozen test questions")
    files = {
        q: {"angry": ["outputs/azure-spoken-ifeval/" + name, sha]} for q, (name, sha) in donors.items()
    }
    prior.source.stage_recordings(dict(tasks={"ifeval": files}), OUT / "audio")
    freeze(
        OUT / "plan.json",
        dict(
            protocol="diffa-paired-uncentered-svd-centroid-v1",
            prior_plan=digest(prior.OUT / "plan.json"),
            donors=digest(DONORS),
            max_rank=MAX_RANK,
            source_styles=["angry", "neutral"],
            transfer_bank=digest(prior.pilot_math.BANK),
        ),
    )
    return manifest, pilot, cases, selection, ids


def geometry(model, fit, cases):
    for row in cases:
        q, style = row["id"], row["style"]
        path = OUT / "geometry" / f"{q}-{style}.json"
        if path.is_file():
            continue
        start_path = prior.gap.OUT / "audio" / row["file"]
        donor_path = OUT / "audio" / "ifeval" / f"{q}-angry.wav"
        start, donor = [
            prior.replay.inputs(model, p, prior.ifeval.INSTRUCTION)["speech_embeds"]
            for p in (start_path, donor_path)
        ]
        distances = donor_distances(
            start, donor, model.model.config.prompt_size, fit["basis"], fit["center"]
        )
        write_json(path, dict(id=q, style=style, **distances))


def run():
    manifest, pilot, cases, selection, ids = prepare()
    if (OUT / "complete.json").exists():
        return
    receipt = digest(OUT / "plan.json")
    captures = [prior.OUT / "captures" / f"{q}.pt" for q in ids]
    if not all(p.is_file() for p in captures):
        raise ValueError("Awaiting connector captures. Use the paired-svd Phi priority launcher.")
    evaluator = prior.ifeval.official_scorer(prior.replay.swap.PILOT / "release")
    with gpu(), torch.inference_mode():
        model = prior.replay.swap.Diffa(pilot["budget"])
        if model.checkpoint != manifest["checkpoint"] or model.settings != json.loads(
            (prior.replay.swap.PILOT / "model.json").read_text()
        ):
            raise ValueError("Changed DIFFA model or decoding settings")
        artifact = OUT / "subspace.pt"
        if not artifact.exists():
            torch.set_num_threads(min(4, torch.get_num_threads()))
            # The original producer stores the same style order for every question.
            indices = [prior.STYLES.index(s) for s in ("angry", "neutral")]
            states = torch.stack(
                [torch.load(p, weights_only=True, map_location="cpu")[indices] for p in captures]
            )
            basis, center, energy = fit_pairs(states[:, 0], states[:, 1])
            rank = prior.select_rank(
                model, selection["records"], {r["id"] for r in cases}, basis, center, folder=OUT
            )
            prior.source.save_tensor(
                artifact,
                dict(basis=basis[:, :rank].contiguous(), center=center, energy=energy, plan=receipt),
            )
        fit = torch.load(artifact, weights_only=True, map_location="cpu")
        if fit["plan"] != receipt:
            raise ValueError("SVD artifact differs from plan")
        geometry(model, fit, cases)
        pending = [r for r in cases if not (OUT / "answers" / f"{r['id']}-{r['style']}.json").exists()]
        prior.evaluate_ifeval(model, fit, pending, pilot, evaluator, OUT)
        prior.transfer(model, fit, manifest, folder=OUT)
    freeze(OUT / "complete.json", dict(ifeval=20, multiarith=60))


def summary():
    artifact = OUT / "subspace.pt"
    if artifact.exists():
        fit = torch.load(artifact, weights_only=True, map_location="cpu")
        rank = fit["basis"].shape[1]
        print(
            f"Paired SVD rank {rank}; {100 * sum(fit['energy'][:rank]):.1f}% of uncentered difference energy."
        )
    else:
        print(
            f"Awaiting paired SVD fit or rank selection ({len(list((OUT / 'selection').glob('*.json')))} selection prompts saved)."
        )
    for style in prior.TEST:
        geom = [json.loads(p.read_text()) for p in (OUT / "geometry").glob(f"*-{style}.json")]
        if geom:
            reductions = [r["reduction"] for r in geom]
            print(
                f"IFEval {style}: closer to the same question’s angry recording on "
                f"{sum(d > 0 for d in reductions)}/{len(geom)}; median projected distance reduction {median(reductions):+.4f}."
            )
        for folder, task, metric in (
            ("answers", "IFEval", "strict"),
            ("transfer", "MultiArith", "flexible-numeric"),
        ):
            pairs = []
            for p in sorted((OUT / folder).glob(f"*-{style}.json")):
                new = json.loads(p.read_text())
                old = json.loads((prior.OUT / folder / p.name).read_text())

                def passed(r, k):
                    value = r[k][metric]
                    return value["prompt"] if task == "IFEval" else value

                baseline = passed(new, "baseline")
                if baseline != passed(old, "baseline"):
                    raise ValueError(f"Baseline mismatch for {p.name}")
                pairs.append((new["id"], baseline, passed(new, "score"), passed(old, "score")))
            svd = {q for q, b, s, o in pairs if s and not b}
            previous = {q for q, b, s, o in pairs if o and not b}
            broken = sum(b and not s for _, b, s, _ in pairs)
            old_broken = sum(b and not o for _, b, _, o in pairs)
            print(
                f"{task} {style} N={len(pairs)}: paired SVD {len(svd)} rescued / {broken} broken; "
                f"prior contrasts {len(previous)} rescued / {old_broken} broken. "
                f"Both {sorted(svd & previous)}, SVD only {sorted(svd - previous)}, prior only {sorted(previous - svd)}."
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "prepare", "summary"))
    action = parser.parse_args().action
    if (ROOT.parent / ".hf_home/hub").is_dir():
        os.environ.setdefault("HF_HOME", str(ROOT.parent / ".hf_home"))
    if action == "prepare":
        prepare()
    elif action == "summary":
        summary()
    else:
        with lock(OUT / ".lock"):
            run()
        summary()
