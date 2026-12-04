"""Compare angry-neutral and sad-neutral connector SVDs on matched spoken IFEval questions."""

import argparse
import json
import os

import torch

import diffa_angry_paired_svd as svd
from v2.utils import ROOT, digest, freeze, gpu, lock, write_json

prior = svd.prior
OUT = svd.OUT / "sad-neutral-geometry"


def read(path):
    return json.loads(path.read_text())


def load(path):
    return torch.load(path, weights_only=True, map_location="cpu")


def prepare():
    source = read(prior.source.PLAN)
    old = read(prior.OUT / "plan.json")
    fit_path = svd.OUT / "subspace.pt"
    fit = load(fit_path)
    ids = old["training"]
    if (
        old["sources"] != digest(prior.source.PLAN)
        or old["training_styles"] != list(prior.STYLES)
        or fit["plan"] != digest(svd.OUT / "plan.json")
        or read(svd.OUT / "plan.json")["prior_plan"] != digest(prior.OUT / "plan.json")
        or len(set(ids)) != len(ids)
        or len(ids) < 6
    ):
        raise ValueError("Source cohort or fitted angry SVD differs.")
    bank = source["tasks"]["ifeval"]
    original_hashes = {q: digest(prior.OUT / "captures" / f"{q}.pt") for q in ids}
    prior.source.stage_recordings(
        dict(tasks={"ifeval": {q: {"sad": bank[q]["sad"]} for q in ids}}),
        prior.source.OUT / "audio",
    )
    freeze(
        OUT / "plan.json",
        dict(
            protocol="paired-connector-svd-geometry-v1",
            fit=digest(fit_path),
            captures=original_hashes,
            ids=ids,
            seed=42,
        ),
    )
    return ids, source["checkpoint"], fit


def alignment(left, right):
    cross = left.double().T @ right.double()
    cosines = torch.linalg.svdvals(cross).clamp(0, 1)
    return dict(
        axis_cosines_abs=cross.abs().tolist(),
        principal_cosines=cosines.tolist(),
        angles_deg=torch.rad2deg(cosines.acos()).tolist(),
        overlap=cosines.square().mean().item(),
    )


def energy_fraction(delta, basis):
    delta = delta.double()
    return ((delta @ basis.double()).square().sum() / delta.square().sum()).item()


def compare(angry, neutral, sad, saved):
    deltas = {"angry": angry.double() - neutral, "sad": sad.double() - neutral}

    def bases(indices):
        return {
            style: svd.fit_pairs(states[indices], neutral[indices])[0]
            for style, states in (("angry", angry), ("sad", sad))
        }

    full = bases(slice(None))
    used = saved.shape[1]
    if min(full["angry"].shape[1], full["sad"].shape[1]) < used:
        raise ValueError(
            "Insufficient nonzero dimensions for the original intervention rank"
        )
    if alignment(full["angry"][:, :used], saved)["overlap"] < 0.99999:
        raise ValueError("Angry space differs from the saved steering fit")
    ranks = range(1, min(b.shape[1] for b in full.values()) + 1)
    splits = torch.randperm(
        len(angry), generator=torch.Generator().manual_seed(42)
    ).tensor_split(2)
    folds = [bases(i) for i in splits]
    result = dict(
        steering_rank=used,
        n=len(angry),
        signed_mean_cosine=torch.nn.functional.cosine_similarity(
            deltas["angry"].mean(0), deltas["sad"].mean(0), dim=0
        ).item(),
        ranks={},
    )
    for k in ranks:
        item = alignment(full["angry"][:, :k], full["sad"][:, :k])
        if any(b.shape[1] < k for f in folds for b in f.values()):
            raise ValueError("Split-half fit lacks the requested dimensions")
        item["split_overlap"] = {
            f"{s}-{t}": alignment(folds[0][s][:, :k], folds[1][t][:, :k])["overlap"]
            for s in deltas
            for t in deltas
        }
        item["heldout_energy"] = {}
        for target, delta in deltas.items():
            # Every question is evaluated once using a basis fitted on the opposite half.
            for source in deltas:
                fractions = [
                    energy_fraction(delta[idx], folds[1 - i][source][:, :k])
                    for i, idx in enumerate(splits)
                ]
                weights = [float(delta[idx].square().sum()) for idx in splits]
                item["heldout_energy"][f"{source}_on_{target}"] = sum(
                    x * w for x, w in zip(fractions, weights)
                ) / sum(weights)
        result["ranks"][str(k)] = item
    return result


def run():
    ids, checkpoint, fit = prepare()
    pending = [q for q in ids if not (OUT / "sad" / f"{q}.pt").is_file()]
    if pending:
        print(f"{len(pending)} sad connector captures pending.", flush=True)
        with gpu(), torch.inference_mode():
            settings = read(prior.replay.swap.PILOT / "model.json")
            model = prior.replay.swap.Diffa(settings["budget"])
            if model.settings != settings or model.checkpoint != checkpoint:
                raise ValueError("Changed source model or decoding settings")
            for i, q in enumerate(pending, 1):
                path = prior.source.OUT / "audio/ifeval" / f"{q}-sad.wav"
                speech = prior.replay.inputs(model, path, prior.ifeval.INSTRUCTION)[
                    "speech_embeds"
                ]
                h = speech[0, model.model.config.prompt_size :].float().mean(0).cpu()
                prior.source.save_tensor(OUT / "sad" / f"{q}.pt", h)
                if i % 20 == 0 or i == len(pending):
                    print(f"{i}/{len(pending)} pending sad captures saved", flush=True)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    original = torch.stack([load(prior.OUT / "captures" / f"{q}.pt") for q in ids])
    sad = torch.stack([load(OUT / "sad" / f"{q}.pt") for q in ids])
    result = compare(
        original[:, prior.STYLES.index("angry")],
        original[:, prior.STYLES.index("neutral")],
        sad,
        fit["basis"],
    )
    write_json(OUT / "geometry.json", result)
    freeze(OUT / "complete.json", dict(questions=len(ids)))


def summary():
    if not (OUT / "geometry.json").exists():
        print(
            f"{len(list((OUT / 'sad').glob('*.pt')))} sad connector captures saved; awaiting geometry."
        )
        return
    r = read(OUT / "geometry.json")
    print(
        f"{r['n']} matched questions; frozen steering rank {r['steering_rank']}. "
        f"Signed cosine of mean sad-neutral and angry-neutral shifts: {r['signed_mean_cosine']:+.3f}"
    )
    for k, item in r["ranks"].items():
        print(
            f"Rank {k}: subspace overlap {item['overlap']:.3f}; principal angles (degrees) "
            + ", ".join(f"{v:.1f}" for v in item["angles_deg"])
        )
        s = item["split_overlap"]
        print(
            f"  Independent halves: angry/angry {s['angry-angry']:.3f}, sad/sad {s['sad-sad']:.3f}, "
            f"angry/sad {s['angry-sad']:.3f}, sad/angry {s['sad-angry']:.3f}."
        )
        e = item["heldout_energy"]
        for t, other in (("sad", "angry"), ("angry", "sad")):
            print(
                f"  Held-out {t}-neutral energy: own axes {e[t + '_on_' + t]:.1%}, "
                f"{other} axes {e[other + '_on_' + t]:.1%}."
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run", "summary"))
    action = parser.parse_args().action
    if (ROOT.parent / ".hf_home/hub").is_dir():
        os.environ.setdefault("HF_HOME", str(ROOT.parent / ".hf_home"))
    if action == "summary":
        summary()
    elif action == "prepare":
        prepare()
    else:
        with lock(OUT / ".lock"):
            run()
        summary()
