"""Reading and writing the artifacts the stages pass on, under the names the sibling Python modules
use (write_embeddings / read_embeddings, write_graph / read_graph, write_labels, write_loadings).

What is passed is brisc's own object: a writer takes the SingleCell a stage ended with, a reader
returns one the next stage can go on with. Run as separate stages, the reader rebuilds it from the
file (a one-column X, since brisc wants one). A driver that runs the stages in one process (sc-brrr's
fuser) swaps these functions for an in-memory handoff, and the three stages then work on one
SingleCell from PCA to clusters, as brisc is meant to be used.
"""
import h5py
import numpy as np
import polars as pl
import scipy.sparse as sp
from brisc import SingleCell

from threads import NUM_THREADS


def _rebuilt(cells, **slots):
    return SingleCell(X=sp.csr_array((len(cells), 1), dtype=np.float32),   # brisc wants an X
                      obs=pl.DataFrame({"cell_id": cells}), var=pl.DataFrame({"gene_id": ["-"]}),
                      num_threads=NUM_THREADS, **slots)


def _write_tsv(path, matrix, ids, id_name):
    # header has the id column named; rows are id + values (the sibling layout)
    cols = [f"PC{i + 1}" for i in range(matrix.shape[1])]
    pl.from_numpy(matrix, schema=cols).insert_column(0, pl.Series(id_name, ids)).write_csv(path, separator="\t")
    print(f"  wrote: {path}")


def write_embeddings(sc, path):
    _write_tsv(path, sc.obsm["pca"].astype(np.float64), sc.obs["cell_id"], "cell_id")


def read_embeddings(path):
    df = pl.read_csv(path, separator="\t")   # first column = cell ids
    return _rebuilt(df[:, 0].to_list(), obsm={"pca": np.ascontiguousarray(df[:, 1:].to_numpy(), dtype=np.float32)})


def write_loadings(sc, path, scale):
    """V = Z'E / s^2 with Z = (X - mu) / sd (sd = 1 without scale), kept sparse. Computed here, not
    in the stage: nothing downstream reads the loadings."""
    E = sc.obsm["pca"].astype(np.float64)
    X = sp.csr_array(sc.X, dtype=np.float64)
    n = X.shape[0]
    mu = X.sum(axis=0) / n
    sd = np.sqrt((X.multiply(X).sum(axis=0) - n * mu**2) / (n - 1)) if scale else np.ones_like(mu)
    ZtE = X.T @ E - np.outer(mu, E.sum(axis=0))
    # a constant gene has no standardised value: it carries no loading
    V = np.divide(ZtE, sd[:, None], out=np.zeros_like(ZtE), where=sd[:, None] > 0) / (E**2).sum(axis=0)
    assert V.shape == (sc.var.height, E.shape[1])
    _write_tsv(path, V, sc.var["gene_id"], "gene_id")


def _write_csr(grp, m):
    for key in ("data", "indices", "indptr"):
        grp.create_dataset(key, data=getattr(m, key))


def write_graph(sc, path):
    """kNN distances (Euclidean, not squared) at the root, brisc's shared-neighbour graph in /connectivities."""
    idx = sc.obsm["neighbors"]
    n, k = idx.shape
    distances = sp.csr_array((np.sqrt(sc.obsm["distances"].ravel()), idx.ravel(), np.arange(0, n * k + 1, k)), shape=(n, n))
    connectivities = sp.csr_array(sc.obsp["shared_neighbors"])
    with h5py.File(path, "w") as h5:
        h5.create_dataset("cell_ids", data=np.array(sc.obs["cell_id"].to_list(), dtype="S"))
        _write_csr(h5, distances)
        _write_csr(h5.create_group("connectivities"), connectivities)
    print(f"  wrote: {path} ({distances.nnz} kNN edges, {connectivities.nnz} SNN edges)")


def _read_csr(grp, n):
    return sp.csr_array((grp["data"][:], grp["indices"][:], grp["indptr"][:]), shape=(n, n))


def neighbor_lists(distances):
    """CSR kNN distances -> (n_cells, k) neighbour indices, nearest first."""
    degree = np.diff(distances.indptr)
    if (degree != degree[0]).any():
        raise SystemExit("the kNN graph has a varying number of neighbours per cell "
                         f"({degree.min()}..{degree.max()}), so brisc's small-cluster "
                         "merge cannot use it; pass --min_cluster_size 1")
    k = int(degree[0])
    order = np.argsort(distances.data.reshape(-1, k), axis=1, kind="stable")
    return np.take_along_axis(distances.indices.reshape(-1, k), order, axis=1).astype(np.uint32)


def read_graph(path, neighbors=True):
    """neighbors=False leaves the kNN lists out (only the small-cluster merge reads them), so a graph
    with a varying number of neighbours per cell can still be clustered."""
    with h5py.File(path, "r") as h5:
        cells = h5["cell_ids"][:].astype(str)
        slots = {"obsp": {"shared_neighbors": _read_csr(h5["connectivities"], len(cells)).astype(np.float32)}}
        if neighbors:
            slots["obsm"] = {"neighbors": neighbor_lists(_read_csr(h5, len(cells)))}
    return _rebuilt(cells, **slots)


def write_labels(sc, path):
    pl.DataFrame({"cell_id": sc.obs["cell_id"], "cluster": sc.obs["cluster"].cast(pl.String)}).write_csv(path, separator="\t")
    print(f"  wrote: {path}")
