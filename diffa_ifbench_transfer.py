"""Apply the frozen flipped PBIF angry direction to neutral, written IFBench."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import tarfile

from diffa_flipped_steering import evaluate
from diffa_model_receipts import model_revisions
from ifbench_placement import FOLDERS, benchmark, make_plan, pilot
from pbif_steering import OUTPUT as SOURCE, LAYER
from rescore_audio_steering import paired
from winning_diffa_sweeps import atomic_text, digest, freeze, read_vector

OUT = Path("outputs/diffa-ifbench-flipped-pbif-angry-x1")
BASE = FOLDERS["diffa"]
ARCHIVE = Path("/workspace/diffa-flipped-if-audit.tar.gz")
VECTOR = SOURCE/"style-vectors.pt"


def baseline_files():
    names = [BASE/"run_config.json", BASE/"official-scored.jsonl"]
    if all(p.is_file() for p in names):
        return [p.read_bytes() for p in names]
    if not ARCHIVE.is_file():
        raise FileNotFoundError(f"Upload {ARCHIVE.name} to /workspace for the completed IFBench controls.")
    with tarfile.open(ARCHIVE, "r:gz") as archive:
        return [archive.extractfile(str(p)).read() for p in names]


def controls(target):
    config, scored = baseline_files()
    reference = json.loads(config)
    # Host-specific WAV paths differ. Compare every other input and decoder setting.
    if {k:v for k,v in reference.items() if k != "records"} != {k:v for k,v in target.items() if k != "records"}:
        raise ValueError("IFBench split, prompt bank, decoder recipe or official verifier changed")
    expected = {(r["question_id"], r["condition"]):r for r in target["records"]}
    checksum = sha256(config).hexdigest()
    rows = {}
    for line in scored.splitlines():
        row = json.loads(line)
        key = row["question_id"], row["condition"]
        record = expected[key]
        if (key in rows or row["run_config_sha256"] != checksum or row["model"] != "diffa"
                or any(row[k] != v for k,v in record.items() if k != "audio_file")
                or any(row[k] != v for k,v in target["recipe"].items())):
            raise ValueError(f"Incompatible natural IFBench control {key}")
        rows[key] = row["official_scores"]
    if rows.keys() != expected.keys() or len(rows) != 600:
        raise ValueError(f"Expected 600 distinct natural IFBench controls; found {len(rows)}")
    return {q:{s:rows[q,s] for s in ("neutral","angry")} for q in target["bank"]}, checksum


def pbif_vector(recipe, max_new_tokens, bank):
    import torch
    source_file = SOURCE/"run_config.json"
    source = json.loads(source_file.read_text())
    vector, meta = read_vector(VECTOR, "angry", LAYER, "answer")
    receipt = digest(source_file)
    if (source["protocol"] != "diffa-pbif-angry-x1-full-answer-v1"
            or (source["layer"], source["group"], source["strength"]) != (31, "answer", 1.)
            or source["model_revisions"] != model_revisions() or source["recipe"] != recipe
            or meta["extraction_ids"] != source["collection_ids"] or len(set(meta["extraction_ids"])) != 99
            or set(meta["extraction_ids"]).intersection(bank) or meta["pairs"] != 99
            or meta["collection_tokens"] != max_new_tokens
            or torch.load(VECTOR, map_location="cpu", weights_only=True)["config_sha256"] != receipt):
        raise ValueError("Incompatible fitted PBIF angry vector or model/decoder settings")
    return vector, receipt, source


def prepare():
    examples = benchmark.setup_official()
    bank = {f'ifbench_{r["key"]}':r for r in examples}
    if len(bank) != 300:
        raise ValueError("Expected the complete 300-prompt IFBench release")
    target = make_plan("diffa", BASE, bank)
    scores, control_hash = controls(target)
    vector, receipt, source = pbif_vector(target["recipe"], target["max_new_tokens"], bank)
    freeze(OUT/"controls.json", scores)
    records = [dict(r, condition="pbif-angry-x1", vector_style="angry") for r in target["records"] if r["style"] == "neutral"]
    plan = dict(target, protocol="diffa-flipped-pbif-to-ifbench-x1-v1", name=OUT.name, records=records,
                model_revisions=source["model_revisions"], vector_file=str(VECTOR), vector_sha256=digest(VECTOR),
                source_config_sha256=receipt, original_ifbench_config_sha256=control_hash,
                controls_sha256=digest(OUT/"controls.json"), layer=LAYER, group="answer", strength=1.)
    freeze(OUT/"run_config.json", plan)
    return plan, vector


def summary(plan):
    rows = pilot.saved(OUT, plan)
    print(f"PBIF → IFBench: {len(rows)}/300 steered neutral responses.", flush=True)
    if not rows:
        return
    if (digest(OUT/"controls.json") != plan["controls_sha256"]
            or any(r["vectors_sha256"] != plan["vector_sha256"] for r in rows.values())):
        raise ValueError("Saved controls or vector checksum changed")
    benchmark.setup_official()
    if any(digest(benchmark.UPSTREAM/p) != h for p,h in plan["verifier_hashes"].items()):
        raise ValueError("Official IFBench verifier changed")
    evaluator = benchmark.official_scorer()
    natural = json.loads((OUT/"controls.json").read_text())
    scores = {q:dict(natural[q], steered=benchmark.score(plan["bank"][q], r["response"], evaluator))
              for (q,_),r in rows.items()}
    result = {}
    for mode in ("loose","strict"):
        for style in ("steered","angry"):
            comparison = paired([(v["neutral"][mode]["prompt"], v[style][mode]["prompt"]) for v in scores.values()])
            result[f"{mode}/{style}"] = comparison
            print(f"{mode} prompt / {style} vs neutral: {comparison['baseline_correct']} → "
                  f"{comparison['steered_correct']}, {comparison['gain_pp']:+.2f} pp, "
                  f"95% CI {comparison['ci95_gain_pp']}, exact p={comparison['mcnemar_exact_p']:.4g}")
        for style in ("neutral","steered","angry"):
            bits = [b for v in scores.values() for b in v[style][mode]["instructions"]]
            print(f"{mode} individual instructions / {style}: {sum(bits)}/{len(bits)}")
    atomic_text(OUT/"summary.json", json.dumps(result, indent=2)+"\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run","summary"))
    action = parser.parse_args().action
    config = OUT/"run_config.json"
    if action == "summary":
        if config.is_file():
            summary(json.loads(config.read_text()))
        else:
            print("Awaiting preparation. Planned 300 steered neutral IFBench responses.")
        return
    with pilot.job_lock(OUT):
        plan, vector = prepare()
        rows = pilot.saved(OUT, plan, repair=True)
        print(f"Verified PBIF vector and 600 IFBench controls. {len(rows)}/300 steered responses saved.", flush=True)
        if len(rows) < len(plan["records"]):
            import torch
            from src.dataloader import build_chat_prompt
            evaluator = benchmark.official_scorer()
            for item in plan["bank"].values():
                benchmark.score(item, "Preflight check.", evaluator)
            with pilot.gpu_queue(), torch.inference_mode():
                backend = pilot.evaluation.night.DiffaBackend()
                def generate(record):
                    pilot.evaluation.context_guard(backend.tokenizer, record["prompt"], build_chat_prompt)
                    return backend.generate(record, dict(plan, prompt=record["prompt"]), capture=False)
                evaluate(OUT, plan, rows, backend.model.llm_model.model.transformer.blocks, generate,
                         {"angry":vector}, digest(config), vector_file=VECTOR)
        summary(plan)


if __name__ == "__main__":
    main()
