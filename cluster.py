#!/usr/bin/env python3
"""CLUST stage, brisc-backed: SingleCell.cluster() (Leiden, RB configuration).

brisc's Leiden is a serial GVE-Leiden, deterministic given the seed. It runs on
/connectivities of neighbors_h5 (symmetric weights), whichever NNG arm wrote it.

Output clusters_tsv: cell_id<TAB>cluster.

brisc also merges clusters smaller than --min_cluster_size into the cluster of
their nearest neighbour, which needs the kNN lists: those are rebuilt from the
root distance CSR, so every cell must have the same number of neighbours there.
"""

import argparse
import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).parent / "src"))
from common import cli  # noqa: E402
import shared_io  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    cli.add_base_args(p)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--neighbors_h5", dest="neighbors_h5", type=Path)
    g.add_argument("--neighbors_corrected_h5", dest="neighbors_h5", type=Path)  # CLUST_C
    p.add_argument("--resolution", type=float, required=True)
    p.add_argument("--random_seed", type=int, required=True)
    p.add_argument("--min_cluster_size", type=int, default=5,
                   help="brisc default; 1 disables the small-cluster merge")
    return p.parse_args()


def run_cluster(sc, resolution, seed, min_cluster_size):
    """sc: a SingleCell with obsp["shared_neighbors"] (and the kNN lists, unless min_cluster_size is 1)."""
    return sc.cluster(QC_column=None, resolution=resolution, seed=seed, min_cluster_size=min_cluster_size,
                      num_threads=1)   # one resolution = one thread, brisc insists


def main():
    args = parse_args()
    print(f"Full command: {' '.join(sys.argv)}")
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    sc = run_cluster(shared_io.read_graph(args.neighbors_h5, neighbors=args.min_cluster_size != 1),
                     args.resolution, args.random_seed, args.min_cluster_size)
    labels = sc.obs["cluster"]
    assert labels.null_count() == 0
    print(f"  {labels.n_unique()} clusters")

    oid = "clusters_corrected_tsv" if "clusters_corrected_tsv" in dict(args.outputs) else "clusters_tsv"
    shared_io.write_labels(sc, cli.output_path(args, oid, "_clusters.tsv"))


if __name__ == "__main__":
    main()
