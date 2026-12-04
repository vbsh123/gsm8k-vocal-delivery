"""Compare single heads on identical angry-only PBIF constraint instances."""
import argparse
import json
from collections import defaultdict
from functools import lru_cache
from heapq import nsmallest
from itertools import combinations
from math import comb


def completed_sets(plan, rows, score):
    controls = plan["controls"]
    eligible = {(q, ref["order"], i) for q, ref in controls.items()
                for i, (neutral, angry) in enumerate(zip(ref["neutral"], ref["angry"], strict=True))
                if angry and not neutral}
    grouped = defaultdict(dict)
    for (q, _), row in rows.items():
        if row["order"] != controls[q]["order"]:
            raise ValueError(f"Unexpected PBIF order for {q}")
        head = f"L{row['layer']:02d}-H{row['head']:02d}"
        grouped[head][q] = row["response"]
    results = {}
    for head, responses in grouped.items():
        if responses.keys() != controls.keys():
            continue
        recovered, broken = set(), set()
        for q, response in responses.items():
            ref = controls[q]
            for i, (baseline, passed) in enumerate(zip(ref["neutral"], score(q, response), strict=True)):
                key = (q, ref["order"], i)
                if key in eligible and passed:
                    recovered.add(key)
                if baseline and not passed:
                    broken.add(key)
        results[head] = recovered, broken
    return eligible, results


def best_partnerships(results, limit):
    """Rank unordered pairs using their observed single-head outcomes."""
    def ranking(pair):
        a, b = pair
        a_hits, a_breaks = results[a]
        b_hits, b_breaks = results[b]
        covered = len(a_hits | b_hits)
        extra = covered - max(len(a_hits), len(b_hits))
        return -covered, len(a_breaks | b_breaks), -extra, a, b

    return nsmallest(limit, combinations(sorted(results), 2), key=ranking)


def print_partnerships(eligible, results, limit):
    print(f"{comb(len(results), 2):,} possible pairs of completed heads.")
    if len(results) < 2:
        print("Waiting for two complete heads.")
        return
    print("Ranked by most angry-only targets covered by either head, then fewest distinct neutral "
          "passes broken by either, then largest gain over the better single head.")
    print("Head A   Head B   Covered   A only   B only   Both   Extra   Broken by either")
    for a, b in best_partnerships(results, limit):
        x, xb = results[a]
        y, yb = results[b]
        covered = len(x | y)
        print(f"{a:8} {b:8} {covered:2}/{len(eligible):<4} {len(x-y):7} {len(y-x):8} "
              f"{len(x & y):6} {covered-max(len(x), len(y)):7} {len(xb | yb):17}")


def best_triple(results):
    """Exact maximum union. Break coverage ties by fewer distinct breaks, then head IDs."""
    if len(results) < 3:
        raise ValueError("Need at least three completed heads")
    targets = sorted(set().union(*(r | b for r, b in results.values())))
    bits = {key: 1 << i for i, key in enumerate(targets)}
    heads = sorted(results, key=lambda h: (-len(results[h][0]), h))
    hits = [sum(bits[k] for k in results[h][0]) for h in heads]
    breaks = [sum(bits[k] for k in results[h][1]) for h in heads]
    sizes = [len(results[h][0]) for h in heads]
    n = len(heads)
    best_count = -1
    best_key = None
    for i in range(n - 2):
        if sum(sizes[i:i+3]) < best_count:
            break
        for j in range(i + 1, n - 1):
            if sizes[i] + sizes[j] + sizes[j+1] < best_count:
                break
            two = hits[i] | hits[j]
            possible = two.bit_count()
            lost = breaks[i] | breaks[j]
            for k in range(j + 1, n):
                if possible + sizes[k] < best_count:
                    break
                count = (two | hits[k]).bit_count()
                if count < best_count:
                    continue
                key = (-count, (lost | breaks[k]).bit_count(),
                       tuple(sorted((heads[i], heads[j], heads[k]))))
                if best_key is None or key < best_key:
                    best_count, best_key = count, key
    return best_key[2]


def report_triple(eligible, results, out):
    from v2.utils import write_json
    triple = best_triple(results)
    covered = set().union(*(results[h][0] for h in triple))
    broken = set().union(*(results[h][1] for h in triple))
    details = {}
    for head in triple:
        other = set().union(*(results[h][0] for h in triple if h != head))
        details[head] = dict(single=len(results[head][0]), unique=len(covered - other))
    path = out / "best-three.json"
    write_json(path, dict(basis="union of separate single-head generations",
               ranked_triples=comb(len(results), 3), heads=list(triple), details=details,
               covered=sorted(covered), broken=sorted(broken), eligible=sorted(eligible),
               per_head={h: dict(recovered=sorted(r), broken=sorted(b)) for h,(r,b) in results.items()}))
    print(f"Best three: {' + '.join(triple)}; single-head union {len(covered)}/{len(eligible)}, "
          f"distinct neutral passes broken by any: {len(broken)}.")
    for h in triple:
        print(f"  {h}: {details[h]['single']} individually, {details[h]['unique']} unique in this trio.")
    print(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--anchor", default="L07-H19")
    parser.add_argument("--compare", nargs="*", default=["L04-H07", "L02-H20"])
    parser.add_argument("--triples", action="store_true", help="Find the best trio from the finished ×1 sweep")
    parser.add_argument("--partnerships", action="store_true", help="Rank pairs across all completed heads")
    parser.add_argument("--top", type=int, default=10, help="Number of partnerships to print (default 10)")
    args = parser.parse_args()
    if args.top < 1:
        parser.error("--top must be positive")
    from kimi_pbif_all_heads import CONFIG, OUT, heads

    if not (OUT / CONFIG).exists():
        print("Awaiting the ×1 sweep.")
        return
    plan = json.loads((OUT / CONFIG).read_text())
    rows = heads.prior.saved(OUT, plan)
    verifier = heads.spoken.pbif.registry(heads.spoken.source_cache())

    @lru_cache(maxsize=8192)
    def bits(q, response):
        return heads.bits(plan, q, {"response": response}, verifier)

    eligible, results = completed_sets(plan, rows, bits)
    print(f"{len(results)} completed heads · {len(plan['controls'])} requests · {len(eligible)} angry-only constraints")
    if args.triples:
        if (plan["strength"] != 1 or len(results) != heads.LAYERS * heads.HEADS
                or len(rows) != len(plan["records"])):
            raise ValueError("The full ×1 sweep is required for the shutdown ranking.")
        report_triple(eligible, results, OUT)
        return
    if args.partnerships:
        print_partnerships(eligible, results, args.top)
        return
    if args.anchor not in results:
        print(f"{args.anchor} has no complete result yet.")
        return
    anchor, breaks = results[args.anchor]
    print(f"{args.anchor} recovered {len(anchor)}/{len(eligible)} and broke {len(breaks)} neutral passes.")
    others = sorted(results.keys() - {args.anchor},
                    key=lambda h: (-len(results[h][0] - anchor), len(results[h][1]), h))
    print("Partner    Both   Anchor only   Partner only   Either   Neither   Partner breaks")
    for h in dict.fromkeys([*args.compare, *others[:5]]):
        if h == args.anchor:
            continue
        if h not in results:
            print(f"{h} has no complete result yet.")
            continue
        hits, lost = results[h]
        print(f"{h:8} {len(anchor & hits):6} {len(anchor - hits):13} {len(hits - anchor):14}"
              f" {len(anchor | hits):8} {len(eligible - (anchor | hits)):9} {len(lost):16}")


if __name__ == "__main__":
    main()
