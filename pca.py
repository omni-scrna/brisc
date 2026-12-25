#!/usr/bin/env python3
"""PCA stage, brisc-backed: SingleCell.pca() (IRLBA, float32).

--scale True scales every gene to zero mean AND unit variance (ddof=1), brisc's
default and Seurat's ScaleData(); --scale False only centres, the estimand of
the scanpy / scrapper / rapids arms (brisc >= 0.3.0). Scaled values are never
clipped (max_value=None; brisc's own default clips at 10). Scores are U*S.

Outputs: embedding_tsv (cells x k, PC1..PCk), loadings_tsv (genes x k).
brisc returns scores only; the loadings are recovered exactly from them as
V = Z'E / s^2 (Z the centred, and with --scale True standardised, matrix, E the
scores, s^2 = colSums(E^2)), without densifying Z.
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
import shared_io  # noqa: E402
from threads import NUM_THREADS  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    cli.add_base_args(p)          # --output_dir, --name, --output id=PATH
    cli.add_stage_args(p, "PCA")  # --normalized_selected_h5
    p.add_argument("--n_components", type=int, required=True)
    p.add_argument("--random_seed", type=int, required=True)
    p.add_argument("--scale", type=lambda s: {"true": True, "false": False}[s.lower()], required=True,
                   help="True: unit-variance genes (brisc's default); False: centre only")
    return p.parse_args()


def read_matrix(path):
    """TENx-layout h5 (genes x cells CSC) -> cells x genes CSR float32, ids."""
    with h5py.File(path, "r") as h5:
        g = h5["matrix"]
        X = sp.csc_array((g["data"][:], g["indices"][:], g["indptr"][:]),
                         shape=tuple(g["shape"][:]))
        return (X.T.tocsr().astype(np.float32),   # brisc refuses float64
                g["barcodes"][:].astype(str), g["genes"][:].astype(str))


def run_pca(X, cells, genes, n_components, seed, scale):
    sc = SingleCell(X=X, obs=pl.DataFrame({"cell_id": cells}),
                    var=pl.DataFrame({"gene_id": genes}), num_threads=NUM_THREADS)
    sc.uns["normalized"] = True   # the NORM stage did it; pca() checks the flag
    return sc.pca(QC_column=None, hvg_column=None, num_PCs=n_components, seed=seed,
                  scale=scale, max_value=None, verbose=True)


def main():
    args = parse_args()
    print(f"Full command: {' '.join(sys.argv)}")
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    X, cells, genes = read_matrix(args.normalized_selected_h5)
    print(f"  matrix (cells x genes): {X.shape}, threads: {NUM_THREADS}")
    sc = run_pca(X, cells, genes, args.n_components, args.random_seed, args.scale)
    E = sc.obsm["pca"]
    assert E.shape == (len(cells), args.n_components) and np.isfinite(E).all()

    shared_io.write_embeddings(sc, cli.output_path(args, "embedding_tsv", "_embedding.tsv"))
    shared_io.write_loadings(sc, cli.output_path(args, "loadings_tsv", "_loadings.tsv"), args.scale)


if __name__ == "__main__":
    main()
