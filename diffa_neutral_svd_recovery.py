"""Apply the frozen IFEval paired-SVD edit to the exact neutral semantic-swap cases."""

import argparse
import os

import diffa_multiarith_neutral_semantic_swap as swap
from diffa_sad_svd_recovery import METRIC, load_fit, read, run_cases, svd
from v2.utils import ROOT, digest, freeze, lock

OUT = svd.OUT / "neutral-semantic-swap-cohort"


def prepare():
    controls = read(swap.OUT / "plan.json")
    pilot, within_fit = swap.pilot.prepare()
    rows = {r["id"]: r for r in pilot["tests"] if r["style"] == "neutral"}
    manifest = read(svd.prior.source.PLAN)
    if (
        len(rows) != 10
        or rows.keys() != controls["cases"].keys()
        or pilot["prompt"] != controls["prompt"]
        or pilot["budget"] != controls["budget"]
        or manifest["checkpoint"] != controls["checkpoint"]
        or within_fit["checkpoint"] != controls["checkpoint"]
    ):
        raise ValueError("Neutral swap cohort, model or generation settings differ")
    audio, references = {}, {}
    for q, r in rows.items():
        path = swap.pilot.OUT / "audio" / r["file"]
        hashes = controls["cases"][q]
        if (
            digest(path) != hashes["neutral"]
            or hashes["neutral"] != manifest["tasks"]["multiarith"][q]["neutral"][1]
            or digest(swap.pilot.answer_path(r)) != hashes["controls"]
        ):
            raise ValueError(f"Neutral recording or steering control differs for {q}")
        saved = read(swap.OUT / "answers" / f"{q}.json")
        if (
            saved["id"] != q
            or saved["scores"]["unsteered"][METRIC]
            or not saved["angry"][METRIC]
        ):
            raise ValueError(f"Expected a matched neutral failure / angry pass for {q}")
        audio[q] = path
        references[q] = dict(**saved["scores"], angry=saved["angry"])
    artifact, fit = load_fit()
    freeze(
        OUT / "plan.json",
        dict(
            protocol="neutral-swap-cohort-paired-svd-v1",
            swap_plan=digest(swap.OUT / "plan.json"),
            fit=digest(artifact),
            source_plan=fit["plan"],
            references=references,
        ),
    )
    return (
        {q: r["example"] for q, r in rows.items()},
        fit,
        controls["checkpoint"],
        audio,
    )


def summary():
    if not (OUT / "plan.json").exists():
        print("Awaiting neutral paired-SVD run.")
        return
    references = read(OUT / "plan.json")["references"]
    rows = [
        read(OUT / "answers" / f"{q}.json")
        for q in references
        if (OUT / "answers" / f"{q}.json").is_file()
    ]
    print(f"{len(rows)}/{len(references)} matched neutral swap cases scored.")
    for metric in (METRIC, "strict-match"):
        if not rows:
            break
        passes = [r["id"] for r in rows if r["score"][metric]]
        counts = {
            arm: sum(references[r["id"]][arm][metric] for r in rows)
            for arm in ("unsteered", "fixed", "adaptive", "swap", "angry")
        }
        print(
            f"{metric}: neutral {counts['unsteered']}, fixed L0 {counts['fixed']}, "
            f"adaptive L0 {counts['adaptive']}, adaptive paired SVD {len(passes)}, "
            f"semantic swap {counts['swap']}, natural angry {counts['angry']}."
        )
        print("  Paired-SVD passes: " + (", ".join(passes) or "none"))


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
            bank, fit, checkpoint, audio = prepare()
            run_cases(bank, fit, checkpoint, "neutral", audio, OUT)
        summary()
