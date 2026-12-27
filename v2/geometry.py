"""Cosines between fitted emotion-minus-neutral directions at each layer."""

from collections import defaultdict
from itertools import combinations

from .utils import digest, write_json


def compare_directions(run):
    import torch

    groups = defaultdict(dict)
    plan = digest(run / "plan.json")
    for path in sorted((run / "vectors").glob("*/direction.pt")):
        fit = torch.load(path, map_location="cpu", weights_only=True)
        if fit["plan_sha256"] != plan:
            raise ValueError(f"Vector and run plan differ: {path}")
        key = fit.get("method", "mean"), fit["layer"], fit["group"], fit["head"], tuple(sorted(fit["collection_ids"]))
        groups[key][fit["emotion"]] = fit["direction"].double()
    rows = []
    for (method, layer, group, head, ids), vectors in groups.items():
        for a, b in combinations(sorted(vectors), 2):
            left, right = vectors[a], vectors[b]
            norm = left.norm() * right.norm()
            rows.append(
                dict(
                    method=method,
                    layer=layer,
                    group=group,
                    head=head,
                    fit_requests=len(ids),
                    left=a,
                    right=b,
                    cosine=float(left.dot(right) / norm) if norm else None,
                )
            )
    write_json(run / "geometry.json", rows)
    print(f"{len(rows)} matched pairs of directions: {run / 'geometry.json'}")
