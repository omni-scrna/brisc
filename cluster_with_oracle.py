#!/usr/bin/env python3
"""CLUST_O stage, brisc Leiden told the number of clusters.

Searches the resolution that gives the count in --rawdata_clusters_truth_num (src/resolution_search.py, the
same schedule as the other modules' cluster-with-oracle) and writes that
partition, so arms compare at matched granularity. Otherwise as cluster.py,
whose loading and clustering it reuses.
"""

import argparse
import json
import sys
from pathlib import Path

import h5py
import polars as pl

sys.path.insert(0, str(Path(__file__).parent / "src"))
import cpu_variant  # noqa: E402  (before brisc: it picks the build at import)
from cluster import neighbor_lists, read_csr, run_cluster  # noqa: E402
from common import cli  # noqa: E402
from resolution_search import search_resolution  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    cli.add_base_args(p)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--neighbors_h5", dest="neighbors_h5", type=Path)
    g.add_argument("--neighbors_corrected_h5", dest="neighbors_h5", type=Path)  # CLUST_C
    p.add_argument("--rawdata_clusters_truth_num", type=Path, required=True,
                   help="file holding the true number of clusters")
    p.add_argument("--random_seed", type=int, required=True)
    p.add_argument("--min_cluster_size", type=int, default=5,
                   help="brisc default; 1 disables the small-cluster merge")
    cpu_variant.add_arg(p)
    args = p.parse_args()
    args.n_clusters = int(args.rawdata_clusters_truth_num.read_text().split()[0])
    if args.n_clusters < 1:
        p.error(f"{args.rawdata_clusters_truth_num}: no positive cluster count")
    return args


def main():
    args = parse_args()
    print(f"Full command: {' '.join(sys.argv)}")
    print(f"  brisc build: {cpu_variant.loaded()} (--cpu_variant {args.cpu_variant})")
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    with h5py.File(args.neighbors_h5, "r") as h5:
        cells = h5["cell_ids"][:].astype(str)
        connectivities = read_csr(h5["connectivities"], len(cells))
        neighbors = None if args.min_cluster_size == 1 else neighbor_lists(read_csr(h5, len(cells)))

    hit = search_resolution(
        lambda r: run_cluster(connectivities, neighbors, cells, r, args.random_seed,
                              args.min_cluster_size),
        args.n_clusters)
    labels = hit["labels"]
    assert len(labels) == len(cells) and labels.null_count() == 0
    print(f"  resolution {hit['resolution']:.5g} gives {hit['k']} clusters "
          f"(target {args.n_clusters}), {hit['probes']} Leiden runs")
    # under the -prof entrypoint denet drops this process's output, so the result is also a file
    Path(args.output_dir, "oracle.json").write_text(
        json.dumps({"resolution": hit["resolution"], "clusters": hit["k"], "probes": hit["probes"]}))

    oid = "clusters_corrected_tsv" if "clusters_corrected_tsv" in dict(args.outputs) else "clusters_tsv"
    out = cli.output_path(args, oid, "_clusters.tsv")
    pl.DataFrame({"cell_id": cells, "cluster": labels}).write_csv(out, separator="\t")
    print(f"  wrote: {out}")


if __name__ == "__main__":
    main()
