"""Select Kimi attention heads using fitting-request adherence gains on spoken PBIF."""
import argparse
from contextlib import ExitStack, contextmanager
import json
from pathlib import Path
import random

import torch
from torch.nn.functional import normalize

import kimi_pbif_spoken_steering as prior
from evaluate_kimi_audio import messages
from winning_diffa_sweeps import digest, freeze

fit, spoken = prior.fit, prior.spoken
OUT = Path("outputs/kimi-pbif-spoken-angry-heads")
ORDERS = spoken.pbif.ORDERS
LAYERS, HEADS, WIDTH = 28, 28, 128
TOP, FOLDS = 8, 5
STRENGTHS = (1., 2.)


def config(base, split, *, whole_answer=False):
    # split_requests already shuffled deterministically, by request.
    plan = dict(protocol="kimi-spoken-pbif-attention-heads-v1", source_sha256=split["source_sha256"],
                rank_ids=split["collection_ids"][:-19], validation_ids=split["collection_ids"][-19:],
                test_ids=split["test_ids"], folds=FOLDS, top=TOP, random_seed=42, strengths=list(STRENGTHS),
                layers=LAYERS, heads=HEADS, head_width=WIDTH, prompt=base["prompt"],
                fit="First prediction, last position before self_attn.o_proj, angry minus neutral",
                selection="Positive association of cross-fitted projection with change in constraint count; "
                          "request-grouped folds, both orders centered within training fold",
                edit="Last prediction position on every native forward; random heads matched by layer and vector norm",
                primary="Mean paired constraint-fraction change across both orders, equal weight per request")
    if whole_answer:
        plan.update(protocol="kimi-spoken-pbif-attention-heads-whole-answer-v1", pooling="whole-answer",
                    fit="Mean last position before self_attn.o_proj over all native prediction forwards "
                        "per natural response, then angry minus neutral, equal weight per order and request",
                    outcome_source="Official constraint checks on the same replay texts used for capture")
    return plan


def json_file(name):
    return json.loads((OUT/name).read_text())


def projections(model):
    layers = fit.kimi.decoder_layers(model)
    result = []
    for block in layers:
        attention = block.self_attn
        if (attention.num_heads, attention.head_dim, attention.o_proj.in_features) != (HEADS, WIDTH, HEADS*WIDTH):
            raise ValueError("Unexpected Kimi attention head geometry")
        result.append(attention.o_proj)
    return result


def head_capture(model, modules, record, base, *, whole_answer=False):
    totals = [None] * len(modules)
    counts = [0] * len(modules)

    def capture_at(index):
        def capture(module, args):
            hidden, = args
            if hidden.ndim != 3 or hidden.shape[0] != 1 or hidden.shape[-1] != HEADS*WIDTH:
                raise ValueError("Expected one native Kimi sequence at the head output projection")
            last = hidden[0, -1].detach().reshape(HEADS, WIDTH)
            if totals[index] is None:
                totals[index] = last.to(dtype=torch.float32, copy=True)
            else:
                totals[index].add_(last)
            counts[index] += 1
        return capture

    params = base["params"] if whole_answer else dict(base["params"], max_new_tokens=1)
    fit.kimi.seed()
    with ExitStack() as stack:
        for index, module in enumerate(modules):
            stack.callback(module.register_forward_pre_hook(capture_at(index)).remove)
        _, response = model.generate(messages(record["audio_file"], record.get("prompt", base["prompt"])), **params)
    if not counts or min(counts) < 1 or len(set(counts)) != 1 or (not whole_answer and counts[0] != 1):
        raise ValueError(f"Inconsistent head capture counts per layer: {counts}")
    return torch.stack([total.div_(counts[0]).cpu() for total in totals]), counts[0], response


def capture_pairs(plan, base):
    whole_answer = plan.get("pooling") == "whole-answer"
    receipt = digest(OUT/"run_config.json")
    directory = OUT/"captures"
    directory.mkdir(exist_ok=True)
    ids = plan["rank_ids"] + plan["validation_ids"]
    records = {(r["question_id"],r["order"],r["style"]):r for r in base["records"] if r["question_id"] in ids}
    pending = [q for q in ids if not (directory/f"{q}.pt").exists()]
    if not pending:
        return
    with fit.gpu_queue(), torch.inference_mode():
        model = fit.kimi.load_model(Path("external/Kimi-Audio"))
        modules = projections(model)
        with spoken.long_audio_guard(model, dict(base, records=list(records.values()))):
            for i,q in enumerate(pending, len(ids)-len(pending)+1):
                deltas = []
                replays = {}
                for order in ORDERS:
                    pair = []
                    for style in fit.STYLES:
                        record = records[q,order,style]
                        if digest(record["audio_file"]) != record["audio_sha256"]:
                            raise ValueError(f"Changed audio for {q}/{order}/{style}")
                        means, count, response = head_capture(model, modules, record, base, whole_answer=whole_answer)
                        pair.append(means)
                        if whole_answer:
                            replays[record["condition"]] = dict(response=response, prediction_forwards=count)
                    deltas.append(pair[1]-pair[0])
                item = dict(q=q, config_sha256=receipt, deltas=torch.stack(deltas))
                if whole_answer:
                    item["replays"] = replays
                fit.kimi.atomic_save(directory/f"{q}.pt", item)
                print(f"Head activations captured {i}/{len(ids)} requests", flush=True)


def correlation(x, y):
    # x: observations × heads. y: one target per observation.
    return (normalize(x-x.mean(0), dim=0) * normalize(y-y.mean(), dim=0)[:,None]).sum(0)


def project(train, other):
    # Each head uses its own mean emotion direction. Standardize separately by order.
    direction = normalize(train.mean((0,1)), dim=-1)
    def along(x):
        return torch.einsum("nohd,hd->noh", x, direction)
    a = along(train)
    return (along(other)-a.mean(0)) / a.std(0, unbiased=False).clamp_min(1e-6)


def rank_heads(x, y):
    predictions = torch.empty_like(x[:,:,:,0])
    targets = torch.empty_like(y)
    folds = torch.arange(len(x)) % FOLDS
    for fold in range(FOLDS):
        train = folds != fold
        predictions[~train] = project(x[train], x[~train])
        targets[~train] = y[~train] - y[train].mean(0)
    return correlation(predictions.flatten(0,1), targets.flatten())


def head_groups(ranking, averages, count=TOP, heads=HEADS):
    ids = torch.argsort(ranking, descending=True, stable=True)[:count].tolist()
    rng = random.Random(42)
    selection, control = [], []
    for index in ids:
        layer, head = divmod(index, heads)
        choices = [h for h in range(heads) if layer*heads+h not in ids and (layer,h) not in control]
        selection.append((layer,head))
        control.append((layer,rng.choice(choices)))
    def vectors(group):
        out = []
        for idx,(layer,head) in zip(ids, group):
            value = averages[layer*heads+head]
            norm = value.norm()
            if norm <= 1e-9:
                raise ValueError(f"Degenerate mean shift at L{layer} H{head}")
            out.append(dict(layer=layer, head=head, delta=value*(averages[idx].norm()/norm)))
        return out
    return {"selected":vectors(selection), "random":vectors(control)}


def bits(base, q, row, verifier):
    return spoken.pbif.checks(base["bank"][q], verifier, row["response"])


def select(plan, base, controls):
    ids = plan["rank_ids"] + plan["validation_ids"]
    receipt = digest(OUT/"run_config.json")
    verifier = spoken.pbif.registry(spoken.source_cache())
    x, y = [], []
    replay_differences = []
    for q in ids:
        item = prior.read_tensor(OUT/"captures"/f"{q}.pt")
        delta = item["deltas"]
        if (item["q"] != q or item["config_sha256"] != receipt or delta.shape != (2,LAYERS,HEADS,WIDTH)
                or not delta.isfinite().all()):
            raise ValueError(f"Incompatible capture for {q}")
        x.append(delta.flatten(1,2))
        changes = []
        for order in ORDERS:
            counts = []
            for style in fit.STYLES:
                condition = f"{order}/{style}"
                natural = controls[q,condition]
                row = natural
                if plan.get("pooling") == "whole-answer":
                    row = item["replays"][condition]
                    if row["response"] != natural["response"]:
                        replay_differences.append([q, condition])
                counts.append(sum(bits(base, q, row, verifier)))
            changes.append(counts[1] - counts[0])
        y.append(changes)
    if plan.get("pooling") == "whole-answer":
        freeze(OUT/"replay-agreement.json", dict(total=len(ids)*len(ORDERS)*len(fit.STYLES),
                                                changed=replay_differences))
    freeze(OUT/"fit-outcomes.json", dict(orders=list(ORDERS), angry_minus_neutral=dict(zip(ids,y,strict=True))))
    x, y = torch.stack(x), torch.tensor(y,dtype=torch.float32)
    n = len(plan["rank_ids"])
    scores = rank_heads(x[:n], y[:n])
    groups = head_groups(scores, x[:n].mean((0,1)))
    selected = [v["layer"]*HEADS+v["head"] for v in groups["selected"]]
    validation = project(x[:n], x[n:])[:,:,selected].mean(-1).flatten()
    targets = (y[n:]-y[:n].mean(0)).flatten()
    diagnostic = float(correlation(validation[:,None], targets)[0])
    info = dict(config_sha256=receipt, outcomes_sha256=digest(OUT/"fit-outcomes.json"), validation_correlation=diagnostic,
                ranking_correlations=scores.tolist(), heads={g:[[v["layer"],v["head"]] for v in edits]
                                                          for g,edits in groups.items()})
    freeze(OUT/"head-selection.json", info)
    path = OUT/"head-vectors.pt"
    if path.exists():
        old = prior.read_tensor(path)
        if old["selection_sha256"] != digest(OUT/"head-selection.json") or any(
                not torch.equal(a["delta"],b["delta"]) or (a["layer"],a["head"])!=(b["layer"],b["head"])
                for g in groups for a,b in zip(groups[g],old["groups"][g],strict=True)):
            raise ValueError("Fitted heads changed since the previous selection")
    else:
        fit.kimi.atomic_save(path, dict(groups=groups, selection_sha256=digest(OUT/"head-selection.json")))
    print(f"Selected {TOP} heads. Independent 19-request projection/gain correlation: {diagnostic:+.3f}", flush=True)


@contextmanager
def edit_heads(modules, edits, strength, *, first_only=False, first_n=None):
    limit = 1 if first_only else first_n
    calls = {}
    by_layer = {}
    for e in edits:
        by_layer.setdefault(e["layer"], []).append(e)
    with ExitStack() as stack:
        for layer, group in by_layer.items():
            module = modules[layer]
            # Transfer the small vectors once per response, outside the generation loop.
            shifts = [(e["head"]*WIDTH,e["delta"].to(module.weight)*strength) for e in group]
            def add(module, args, shifts=shifts):
                if limit is not None:
                    count = calls.get(module, 0)
                    if count >= limit:
                        return None
                    calls[module] = count + 1
                hidden, = args
                updated = hidden.clone()
                for start,delta in shifts:
                    updated[:, -1, start:start+WIDTH] += delta
                return (updated,)
            stack.callback(module.register_forward_pre_hook(add).remove)
        yield


TIED_HEADS = ((2, 22), (14, 0))
TIED_LABELS = tuple(f"L{layer:02d}-H{head:02d}" for layer, head in TIED_HEADS)
TIED_PAIR = "+".join(TIED_LABELS)


def trials(stage, plan, base):
    path = OUT/"head-vectors.pt"
    artifact = prior.read_tensor(path)
    if artifact["selection_sha256"] != digest(OUT/"head-selection.json"):
        raise ValueError("Head selection and vectors differ")
    strength = None
    if stage != "validation":
        choice = json_file("strength.json")
        if choice["validation_config_sha256"] != digest(OUT/"validation/run_config.json") or choice["vectors_sha256"] != digest(path):
            raise ValueError("Validation strength and selected vectors differ")
        strength = choice["strength"]
    arms = ({f"selected-x{a:g}":("selected",a) for a in STRENGTHS} if stage=="validation"
            else {g:(g,strength) for g in ("selected","random")})
    groups = artifact["groups"]
    matched_heads = []
    if stage == "individual":
        arms, singletons = {}, {}
        for selected, control in zip(groups["selected"], groups["random"], strict=True):
            labels = []
            for group, head in (("selected", selected), ("random", control)):
                label = f"{group}-L{head['layer']:02d}-H{head['head']:02d}"
                singletons[label] = [head]
                arms[label] = (label, strength)
                labels.append(label)
            matched_heads.append(labels)
        groups = singletons
    elif stage == "heldout-tied":
        selected = {(e["layer"], e["head"]): e for e in groups["selected"]}
        if not all(key in selected for key in TIED_HEADS):
            raise ValueError("Expected L02-H22 and L14-H00 in the original fitted selection")
        groups = {label: [selected[key]] for label, key in zip(TIED_LABELS, TIED_HEADS, strict=True)}
        groups[TIED_PAIR] = [selected[key] for key in TIED_HEADS]
        arms = {label: (label, strength) for label in groups}
    ids = plan["validation_ids"] if stage in ("validation", "individual") else plan["test_ids"]
    records = [dict(r, condition=f"{r['order']}/{label}", arm=label) for r in base["records"]
               if r["style"]=="neutral" and r["question_id"] in ids for label in arms]
    folder = OUT/stage
    recipe = dict(base, protocol=plan["protocol"], bank={q:base["bank"][q] for q in ids}, records=records,
                  fit_config_sha256=digest(OUT/"run_config.json"), vectors_sha256=digest(path),
                  arms={a:list(v) for a,v in arms.items()})
    if stage == "heldout-tied":
        recipe["head_locations"] = {arm: [[e["layer"], e["head"]] for e in edits]
                                    for arm, edits in groups.items()}
        recipe["edit_schedule"] = "every prediction"
    if matched_heads:
        recipe["matched_heads"] = matched_heads
    first_only = stage == "heldout-first"
    if first_only:
        recipe["edit_schedule"] = "first prediction only"
    freeze(folder/"run_config.json", recipe)
    def guard(model,r):
        group,alpha = arms[r["arm"]]
        return edit_heads(projections(model), groups[group], alpha, first_only=first_only)
    fit.spoken.generate(recipe, folder, input_guard=spoken.long_audio_guard, response_guard=guard)


def changes(q, first, second):
    gains = sum(b and not a for a,b in zip(first,second,strict=True))
    losses = sum(a and not b for a,b in zip(first,second,strict=True))
    if len(first)!=7:
        raise ValueError(f"Unexpected number of checks for {q}")
    return gains, losses


def compare(ids, scores, arm, ref, orders=ORDERS):
    good = bad = 0
    differences = []
    for q in ids:
        if not all((q,o,s) in scores for o in orders for s in (ref,arm)):
            continue
        net = 0
        for o in orders:
            g,b = changes(q,scores[q,o,ref],scores[q,o,arm])
            good += g
            bad += b
            net += g-b
        differences.append(net/(7*len(orders)))
    if not differences:
        return dict(n=0)
    return dict(n=len(differences), rescued=good, broken=bad, **spoken.pbif.paired_mean(differences))


def score_stage(stage, base, controls):
    folder = OUT/stage
    recipe = json.loads((folder/"run_config.json").read_text())
    rows = prior.saved(folder, recipe)
    scores = {}
    verifier = spoken.pbif.registry(spoken.source_cache())
    for (q,_),r in rows.items():
        o = r["order"]
        scores[q,o,r["arm"]] = bits(base,q,r,verifier)
        for s in fit.STYLES:
            if (q,o,s) not in scores:
                scores[q,o,s] = bits(base,q,controls[q,f"{o}/{s}"],verifier)
    ids = list(recipe["bank"])
    print(f"{stage}: {len(rows)}/{len(recipe['records'])} neutral generations")
    # Compare the natural reference on exactly the same completed requests as both interventions.
    matched = [q for q in ids if all((q,o,a) in scores for o in ORDERS for a in recipe["arms"])]
    pairs = [(a,"neutral") for a in recipe["arms"]] + [("angry","neutral")]
    if stage == "individual":
        pairs.extend(recipe["matched_heads"])
    elif stage == "heldout-tied":
        pairs.extend((TIED_PAIR, single) for single in TIED_LABELS)
    elif stage != "validation":
        pairs.append(("selected","random"))
    results = {}
    for arm,ref in pairs:
        v = compare(matched,scores,arm,ref)
        results[f"{arm}/{ref}"] = v
        if v["n"]:
            print(f"  {arm} vs {ref}, {v['n']} requests: {v['gain_pp']:+.2f} pp, 95% CI {v['ci95_pp']}, "
                  f"p={v['p']}, {v['rescued']} rescued / {v['broken']} broken constraints")
    if stage in ("heldout", "heldout-first") and matched:
        for order in ORDERS:
            v = compare(matched, scores, "selected", "neutral", (order,))
            results[f"selected/neutral/{order}"] = v
            print(f"  {order} selected vs neutral: {v['gain_pp']:+.2f} pp, 95% CI {v['ci95_pp']}, p={v['p']}")
    if len(matched)==len(ids):
        freeze(folder/"paired-results.json", results)
    if stage == "heldout-first" and (OUT/"heldout/run_config.json").exists():
        every_recipe = json_file("heldout/run_config.json")
        if dict(every_recipe, edit_schedule="first prediction only") != recipe:
            raise ValueError("The timing arms must share the same inputs, vectors, strength and records")
        for (q,_), r in prior.saved(OUT/"heldout", every_recipe).items():
            scores[q,r["order"],r["arm"]+"-every"] = bits(base,q,r,verifier)
        timing = {}
        for arm in recipe["arms"]:
            v = compare(matched, scores, arm, arm+"-every")
            timing[arm] = v
            if v["n"]:
                print(f"  {arm} first vs every, {v['n']} requests: {v['gain_pp']:+.2f} pp, "
                      f"95% CI {v['ci95_pp']}, p={v['p']}")
        if all(v["n"] == len(ids) for v in timing.values()):
            freeze(folder/"paired-timing.json", timing)
    return results


def summary(plan, base, controls):
    captures = sum((OUT/"captures"/f"{q}.pt").exists() for q in plan["rank_ids"]+plan["validation_ids"])
    label = "Whole-answer" if plan.get("pooling") == "whole-answer" else "First-prediction"
    print(f"{label} captures: {captures}/99 requests (two orders, both deliveries).")
    if (OUT/"replay-agreement.json").exists():
        agreement = json_file("replay-agreement.json")
        print(f"Capture texts differing from archived natural controls: {len(agreement['changed'])}/{agreement['total']}")
    if (OUT/"head-selection.json").exists():
        s = json_file("head-selection.json")
        print(f"Selected [layer, head]: {s['heads']['selected']}; validation correlation {s['validation_correlation']:+.3f}")
    if (OUT/"strength.json").exists():
        print(f"Frozen strength: {json_file('strength.json')['strength']}×")
    for stage in ("validation","heldout","heldout-first"):
        if (OUT/stage/"run_config.json").exists():
            score_stage(stage, base, controls)


def main():
    global OUT
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("prepare","capture","select","validation","choose","heldout","heldout-first","individual","heldout-tied","tied-summary","checks-summary","summary"))
    p.add_argument("--whole-answer", action="store_true", help="Average pre-o_proj heads over all natural predictions")
    args = p.parse_args()
    if args.whole_answer and args.action in ("individual", "checks-summary", "heldout-tied", "tied-summary"):
        p.error("These checks use the original first-prediction ranking")
    if args.whole_answer:
        OUT = Path("outputs/kimi-pbif-spoken-angry-heads-whole-answer")
    base, controls, split = prior.inputs()
    plan = config(base, split, whole_answer=args.whole_answer)
    if args.action == "tied-summary":
        if (OUT/"heldout-tied/run_config.json").is_file():
            score_stage("heldout-tied", base, controls)
        else:
            print(f"Awaiting generation: {len(plan['test_ids'])} held-out requests, both orders, three arms.")
        return
    if args.action == "checks-summary":
        for stage, label in (("individual", "Individual heads, every prediction (19 validation requests)"),
                             ("heldout-first", "All eight heads, first prediction (99 held-out requests)")):
            print(label)
            if (OUT/stage/"run_config.json").is_file():
                score_stage(stage, base, controls)
            else:
                print("Awaiting generation.")
        return
    if args.action=="summary":
        summary(plan, base, controls)
        return
    with prior.job_lock(OUT, wait=args.action == "heldout-tied"):
        freeze(OUT/"run_config.json", plan)
        if args.action=="prepare":
            print("Ready: 80 head-ranking, 19 validation, 99 held-out requests; both orders stay paired.")
        elif args.action=="capture":
            capture_pairs(plan, base)
        elif args.action=="select":
            select(plan, base, controls)
        elif args.action=="choose":
            results = score_stage("validation", base, controls)
            values = [results[f"selected-x{a:g}/neutral"] for a in STRENGTHS]
            if any(v["n"]!=len(plan["validation_ids"]) for v in values):
                raise ValueError("Strength selection requires every validation response")
            best = max(zip(STRENGTHS,values), key=lambda pair: pair[1]["gain_pp"])[0]
            freeze(OUT/"strength.json",dict(strength=best,validation_config_sha256=digest(OUT/"validation/run_config.json"),
                                            vectors_sha256=digest(OUT/"head-vectors.pt")))
        else:
            trials(args.action, plan, base)


if __name__=="__main__":
    main()
