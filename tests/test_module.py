#!/usr/bin/env python3
"""Chain pca -> knn -> cluster on the fixture and check the stage contracts.
Run: pixi run test"""

import subprocess
import sys
import tempfile
from pathlib import Path

import h5py
import numpy as np
import polars as pl
import scipy.sparse as sp

ROOT = Path(__file__).parent.parent
H5 = ROOT / "tests/data/datasets_normalized_selected.h5"
K, NN = 10, 15


def run(script, out, *args):
    subprocess.run([sys.executable, ROOT / script, "--output_dir", out, "--name", "t",
                    *map(str, args)], check=True, stdout=subprocess.DEVNULL)


def table(path):
    df = pl.read_csv(path, separator="\t")
    return df[:, 0].to_list(), df[:, 1:].to_numpy()


with tempfile.TemporaryDirectory() as out:
    out = Path(out)

    # PCA: scores and loadings equal a dense SVD, up to sign; centred only first (--scale False),
    # then standardised (--scale True), whose outputs the stages below run on
    X = None
    for scale in (False, True):
        run("pca.py", out, "--normalized_selected_h5", H5, "--n_components", K, "--random_seed", 42,
            "--scale", scale)
        cells, E = table(out / "t_embedding.tsv")
        genes, V = table(out / "t_loadings.tsv")
        if X is None:
            with h5py.File(H5) as h5:
                g = h5["matrix"]
                X = sp.csc_array((g["data"][:], g["indices"][:], g["indptr"][:]),
                                 shape=tuple(g["shape"][:])).T.toarray()
        Z = (X - X.mean(0)) / (X.std(0, ddof=1) if scale else 1)
        U, S, Vt = np.linalg.svd(Z, full_matrices=False)
        assert np.allclose(np.abs(E), np.abs(U[:, :K] * S[:K]), atol=1e-3 * S[0]), scale
        assert np.allclose(np.abs(V), np.abs(Vt[:K].T), atol=1e-3), scale
    with h5py.File(H5) as h5:
        g = h5["matrix"]
        assert cells == list(g["barcodes"][:].astype(str))
        assert genes == list(g["genes"][:].astype(str))

    # kNN: n_neighbors - 1 Euclidean neighbours per cell, near-exact, symmetric SNN
    run("knn.py", out, "--embedding_tsv", out / "t_embedding.tsv", "--n_neighbors", NN, "--random_seed", 42)
    with h5py.File(out / "t_neighbors.h5") as h5:
        n = len(cells)
        assert list(h5["cell_ids"][:].astype(str)) == cells
        D = sp.csr_array((h5["data"][:], h5["indices"][:], h5["indptr"][:]), shape=(n, n))
        C = h5["connectivities"]
        C = sp.csr_array((C["data"][:], C["indices"][:], C["indptr"][:]), shape=(n, n))
    assert (np.diff(D.indptr) == NN - 1).all() and D.diagonal().sum() == 0
    exact = np.sqrt(((E[:, None, :] - E[None, :200, :]) ** 2).sum(-1)).T   # first 200 cells
    truth = np.argsort(exact, axis=1)[:, 1:NN]
    recall = np.mean([len(set(D.indices[D.indptr[i]:D.indptr[i + 1]]) & set(truth[i])) / (NN - 1)
                      for i in range(200)])
    assert recall > 0.95, recall
    i = D.indices[0]
    assert np.isclose(D.data[0], np.linalg.norm(E[0] - E[i]), rtol=1e-4)   # not squared
    assert abs(C - C.T).max() == 0 and C.data.min() > 0 and C.data.max() <= 1

    # Leiden: every cell labelled, same seed = same partition, resolution moves k
    def clusters(tag, res, *extra):
        run("cluster.py", out / tag, "--neighbors_h5", out / "t_neighbors.h5",
            "--resolution", res, "--random_seed", 42, *extra)
        df = pl.read_csv(out / tag / "t_clusters.tsv", separator="\t")
        assert df.columns == ["cell_id", "cluster"] and df["cell_id"].to_list() == cells
        return df["cluster"]

    a, b = clusters("a", 1.0), clusters("b", 1.0)
    assert a.equals(b) and a.null_count() == 0
    assert 1 < clusters("c", 0.2).n_unique() < a.n_unique()
    clusters("d", 1.0, "--min_cluster_size", 1)   # the path that skips the kNN lists

    # One SingleCell through the three stages in one process (what a fusing driver does by swapping
    # src/shared_io.py's functions for an in-memory handoff): the same partition as the stage files give
    sys.path[:0] = [str(ROOT), str(ROOT / "src")]
    import cluster as cluster_stage, knn as knn_stage, pca as pca_stage
    sc = pca_stage.run_pca(*pca_stage.read_matrix(H5), K, 42, True)
    sc = cluster_stage.run_cluster(knn_stage.run_knn(sc, NN, 42), 1.0, 42, 5)
    assert sc.obs["cluster"].cast(pl.String).to_list() == [str(x) for x in a.to_list()]

print("OK")
