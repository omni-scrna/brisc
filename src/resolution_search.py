"""Bisect the Leiden resolution toward a target cluster count (the
cluster-with-oracle entrypoint).

Twin of resolution_search.R (bixverse module), copied byte for byte into the
brisc, scanpy and rapids-singlecell modules: the same steps, so every oracle
arm searches the same schedule. tests/resolution_search_cases.json pins the
probe sequence both must reproduce; change the two together.

From hi = 1, multiply hi by 4 until it reaches n clusters (stop past 1000),
then bisect on log(resolution) between lo = 1e-3 and hi. The count rises with
the resolution but not strictly (it can step past n, or dip), so every probe is
scored and the closest one kept, ties to the lower resolution. Stops on an
exact hit, when hi / lo < 1 + 1e-4, or after max_iter bisection probes. If n is
out of reach (below the graph's component count, or past hi), the closest
partition is returned.
"""

import math


def search_resolution(cluster_at, n, lo=1e-3, hi=1.0, max_iter=40, log=print):
    """cluster_at(resolution) -> labels. Returns dict resolution, k, labels, probes."""
    best = {"k": math.inf, "resolution": math.inf}
    probes = 0

    def probe(r):
        nonlocal best, probes
        probes += 1
        labels = cluster_at(r)
        k = len(set(labels))
        log(f"  resolution {r:.5g} -> {k} clusters")
        d, bd = abs(k - n), abs(best["k"] - n)
        if d < bd or (d == bd and r < best["resolution"]):
            best = {"resolution": r, "k": k, "labels": labels}
        return k

    while probe(hi) < n and hi < 1000:
        lo, hi = hi, hi * 4
    for _ in range(max_iter):
        if best["k"] == n or hi / lo < 1 + 1e-4:
            break
        mid = math.sqrt(lo * hi)
        if probe(mid) < n:
            lo = mid
        else:
            hi = mid
    return {**best, "probes": probes}

