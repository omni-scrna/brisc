#!/usr/bin/env python3
"""NNG stage, brisc-backed: SingleCell.neighbors() + shared_neighbors().

neighbors() is an approximate IVF-flat search (k-means, then exhaustive search
of the nearest clusters); shared_neighbors() is the Jaccard SNN graph brisc
clusters on (Seurat's definition, no diagonal).

Output neighbors_h5, the layout every CLUST arm and graph metric reads:
  /cell_ids                               bytes (n_cells,)
  /data /indices /indptr                  kNN distances, CSR, at the root
  /connectivities/{data,indices,indptr}   SNN Jaccard weights, CSR, symmetric

Two conversions to the stage's conventions, both scanpy's:
  - n_neighbors counts the cell itself, brisc's num_neighbors does not, so
    num_neighbors = n_neighbors - 1 (the same row degree as nn_scanpy).
  - distances are Euclidean; brisc stores them squared.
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
    g.add_argument("--embedding_tsv", dest="embedding_tsv", type=Path)
    g.add_argument("--corrected_tsv", dest="embedding_tsv", type=Path)  # NNG_C
    p.add_argument("--n_neighbors", type=int, required=True,
                   help="neighbourhood size, the cell itself included")
    p.add_argument("--random_seed", type=int, required=True)
    return p.parse_args()


def run_knn(sc, n_neighbors, seed):
    """sc: a SingleCell with obsm["pca"]; returns it with the kNN lists and the shared-neighbour graph."""
    sc = sc.neighbors(QC_column=None, num_neighbors=n_neighbors - 1, seed=seed)
    return sc.shared_neighbors(QC_column=None)


def main():
    args = parse_args()
    print(f"Full command: {' '.join(sys.argv)}")
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    sc = run_knn(shared_io.read_embeddings(args.embedding_tsv), args.n_neighbors, args.random_seed)
    assert sc.obsm["neighbors"].shape == (sc.obs.height, args.n_neighbors - 1)

    oid = "neighbors_corrected_h5" if "neighbors_corrected_h5" in dict(args.outputs) else "neighbors_h5"
    shared_io.write_graph(sc, cli.output_path(args, oid, "_neighbors.h5"))


if __name__ == "__main__":
    main()
