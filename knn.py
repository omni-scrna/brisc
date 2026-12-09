#!/usr/bin/env python3
"""NNG stage, brisc-backed: SingleCell.neighbors() + shared_neighbors().

neighbors() is an approximate IVF-flat search (k-means, then exhaustive search
of the nearest clusters); shared_neighbors() is the Jaccard SNN graph brisc
clusters on (Seurat's definition, no diagonal).

Output neighbors_h5, the layout every CLUST arm and graph metric reads:
  /cell_ids                               bytes (n_cells,)
  /data /indices /indptr                  kNN distances, CSR, at the root
  /connectivities/{data,indices,indptr}   SNN Jaccard weights, CSR, symmetric

--connectivities sets the edge weights written as /connectivities, on the same
neighbours:
  native  brisc's shared_neighbors() (today's behaviour, the default).
  snn     Seurat's SNN as every kNN module writes it: |N_i & N_j| / |N_i | N_j| over
          neighbour sets with each cell itself included, edges below --snn_prune
          (default 1/15, Seurat's prune.SNN) removed, diagonal 1. The index is
          igraph's (Graph.similarity_jaccard, loops=True).
  umap    UMAP's fuzzy simplicial set: umap-learn's fuzzy_simplicial_set on these
          neighbours, with its defaults.

Two conversions to the stage's conventions, both scanpy's:
  - n_neighbors counts the cell itself, brisc's num_neighbors does not, so
    num_neighbors = n_neighbors - 1 (the same row degree as nn_scanpy).
  - distances are Euclidean; brisc stores them squared.
"""

import argparse
import sys
from pathlib import Path

import h5py
import numpy as np
import polars as pl
import scipy.sparse as sp
from brisc import SingleCell

sys.path.insert(0, str(Path(__file__).parent / "src"))
from common import cli  # noqa: E402
from threads import NUM_THREADS  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    cli.add_base_args(p)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--embedding_tsv", dest="embedding_tsv", type=Path)
    g.add_argument("--corrected_tsv", dest="embedding_tsv", type=Path)  # NNG_C
    p.add_argument("--n_neighbors", type=int, required=True,
                   help="neighbourhood size, the cell itself included")
    p.add_argument("--random_seed", type=int, required=True)
    p.add_argument("--connectivities", choices=["native", "snn", "umap"], default="native",
                   help="edge weights: native (brisc's shared_neighbors), snn (Seurat's SNN) or umap")
    p.add_argument("--snn_prune", type=float, default=1 / 15,
                   help="--connectivities snn: drop edges below this Jaccard index (Seurat's prune.SNN)")
    return p.parse_args()


def _knn_edges(distances):
    """(rows, cols) of every stored kNN entry: a neighbour at distance 0 (a duplicate
    cell) is stored explicitly and is a neighbour, so this reads the structure, not
    the values (`nonzero()` would drop it)."""
    rows = np.repeat(np.arange(distances.shape[0]), np.diff(distances.indptr))
    return rows, distances.indices


def snn_connectivities(distances, prune=1 / 15, chunk=1_000_000):
    """Seurat's SNN graph (FindNeighbors' prune.SNN) from a kNN graph, with igraph's
    Jaccard index: Graph.similarity_jaccard(mode="out", loops=True) is
    |N_i & N_j| / |N_i | N_j| over out-neighbour sets with each cell itself included.
    It is asked only for the pairs that share a neighbour (A A^T, self included), the
    only ones with a non-zero index, in chunks; edges below `prune` dropped.
    Symmetric, diagonal 1."""
    import igraph

    n = distances.shape[0]
    rows, cols = _knn_edges(distances)
    g = igraph.Graph(n=n, edges=list(zip(rows.tolist(), cols.tolist())), directed=True)
    a = sp.csr_array((np.ones(len(rows), dtype=np.int32), (rows, cols)), shape=(n, n))
    a = a + sp.eye_array(n, dtype=np.int32, format="csr")
    cand = sp.triu(a @ a.T).tocoo()                     # i <= j sharing a neighbour
    r, c = cand.row, cand.col
    jac = np.concatenate([
        g.similarity_jaccard(pairs=list(zip(r[s:s + chunk].tolist(), c[s:s + chunk].tolist())),
                             mode="out", loops=True)
        for s in range(0, len(r), chunk)]) if len(r) else np.zeros(0)
    keep = jac >= prune
    r, c, jac = r[keep], c[keep], jac[keep]
    off = r != c                                          # mirror the upper triangle
    return sp.csr_array((np.concatenate([jac, jac[off]]),
                         (np.concatenate([r, c[off]]), np.concatenate([c, r[off]]))), shape=(n, n))


def umap_connectivities(distances):
    """UMAP's fuzzy simplicial set: umap-learn's fuzzy_simplicial_set, with its defaults,
    on each cell's neighbours (itself first, at distance 0, as umap-learn's own search
    returns them)."""
    from umap.umap_ import fuzzy_simplicial_set

    idx, dst = with_self(distances)
    g, _, _ = fuzzy_simplicial_set(sp.coo_matrix((idx.shape[0], 1)), idx.shape[1], None, None,
                                   knn_indices=np.ascontiguousarray(idx),
                                   knn_dists=np.ascontiguousarray(dst))
    return sp.csr_array(g)


def with_self(distances):
    """Each cell's neighbours as dense (n x k) index and distance arrays, itself first at
    distance 0, the rest nearest first: the layout umap-learn's knn_indices/knn_dists take."""
    n = distances.shape[0]
    k = np.diff(distances.indptr)[0]
    idx = distances.indices.reshape(n, k)
    dst = distances.data.reshape(n, k)
    order = np.argsort(dst, axis=1, kind="stable")
    idx, dst = np.take_along_axis(idx, order, 1), np.take_along_axis(dst, order, 1)
    return (np.hstack([np.arange(n)[:, None], idx]),
            np.hstack([np.zeros((n, 1)), dst]))


def run_knn(embedding, cells, n_neighbors, seed):
    """-> (distances, connectivities), both CSR n_cells x n_cells."""
    sc = SingleCell(X=sp.csr_array((len(cells), 1), dtype=np.float32),   # brisc wants an X
                    obs=pl.DataFrame({"cell_id": cells}),
                    var=pl.DataFrame({"gene_id": ["-"]}),
                    obsm={"pca": np.ascontiguousarray(embedding, dtype=np.float32)},
                    num_threads=NUM_THREADS)
    sc = sc.neighbors(QC_column=None, num_neighbors=n_neighbors - 1, seed=seed)
    sc = sc.shared_neighbors(QC_column=None)
    idx = sc.obsm["neighbors"]
    n, k = idx.shape
    distances = sp.csr_array(
        (np.sqrt(sc.obsm["distances"].ravel()), idx.ravel(), np.arange(0, n * k + 1, k)),
        shape=(n, n))
    return distances, sp.csr_array(sc.obsp["shared_neighbors"])


def write_csr(grp, m):
    for key in ("data", "indices", "indptr"):
        grp.create_dataset(key, data=getattr(m, key))


def main():
    args = parse_args()
    print(f"Full command: {' '.join(sys.argv)}")
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    df = pl.read_csv(args.embedding_tsv, separator="\t")   # first column = cell ids
    cells = df[:, 0].to_list()
    distances, connectivities = run_knn(df[:, 1:].to_numpy(), cells,
                                        args.n_neighbors, args.random_seed)
    assert (np.diff(distances.indptr) == args.n_neighbors - 1).all()
    if args.connectivities == "snn":
        connectivities = snn_connectivities(distances, args.snn_prune)
    elif args.connectivities == "umap":
        connectivities = umap_connectivities(distances)

    oid = "neighbors_corrected_h5" if "neighbors_corrected_h5" in dict(args.outputs) else "neighbors_h5"
    out = cli.output_path(args, oid, "_neighbors.h5")
    with h5py.File(out, "w") as h5:
        h5.create_dataset("cell_ids", data=np.array(cells, dtype="S"))
        write_csr(h5, distances)
        write_csr(h5.create_group("connectivities"), connectivities)
    print(f"  wrote: {out} ({distances.nnz} kNN edges, {connectivities.nnz} {args.connectivities} edges)")


if __name__ == "__main__":
    main()
