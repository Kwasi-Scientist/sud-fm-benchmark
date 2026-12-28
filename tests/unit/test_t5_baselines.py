"""Unit tests for Ticket T5 baselines: fold-safe HVG+PCA, sparse pseudobulk, and scVI guards."""

from __future__ import annotations

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from sud_fm_bench.baselines.pca_linear import fit_transform_hvg_pca
from sud_fm_bench.baselines.pseudobulk_de import aggregate_pseudobulk_counts
from sud_fm_bench.baselines.scvi_model import fit_transform_scvi
from sud_fm_bench.splits import build_donor_cv_splits


def test_hvg_pca_is_strictly_fold_safe_against_test_mutation(
    synthetic_dlpfc_bundle: tuple[ad.AnnData, pd.DataFrame],
) -> None:
    adata, _ = synthetic_dlpfc_bundle
    f0 = build_donor_cv_splits(adata, n_splits=4, seed=42)[0]

    z_tr_orig, _, hvgs_orig = fit_transform_hvg_pca(
        adata, f0.train_idx, f0.test_idx, n_top_hvgs=80, n_comps=8, seed=42
    )

    # Severely corrupt held-out test rows; training HVGs and z_train must remain bit-identical
    mutated = adata.copy()
    x_mut = mutated.X.toarray()
    x_mut[f0.test_idx] = 99.0
    mutated.X = sparse.csr_matrix(x_mut, dtype=np.float32)

    c_mut = mutated.layers["counts"].toarray()
    c_mut[f0.test_idx] = 500
    mutated.layers["counts"] = sparse.csr_matrix(c_mut, dtype=np.int32)

    z_tr_mut, _, hvgs_mut = fit_transform_hvg_pca(
        mutated, f0.train_idx, f0.test_idx, n_top_hvgs=80, n_comps=8, seed=42
    )

    assert hvgs_orig == hvgs_mut
    np.testing.assert_allclose(z_tr_orig, z_tr_mut, rtol=1e-6, atol=1e-6)


def test_hvg_pca_rejects_overlapping_indices(
    synthetic_dlpfc_bundle: tuple[ad.AnnData, pd.DataFrame],
) -> None:
    adata, _ = synthetic_dlpfc_bundle
    with pytest.raises(ValueError, match="overlap"):
        fit_transform_hvg_pca(
            adata,
            train_idx=np.array([0, 1, 2, 3, 4]),
            test_idx=np.array([4, 5, 6]),
            n_top_hvgs=20,
            n_comps=2,
        )


def test_pseudobulk_multi_cell_class_conserves_total_umis(
    synthetic_dlpfc_bundle: tuple[ad.AnnData, pd.DataFrame],
) -> None:
    adata, _ = synthetic_dlpfc_bundle
    # Every (donor, cell_class) in synthetic_dlpfc_bundle has >= 33 nuclei
    pb_counts, pb_meta = aggregate_pseudobulk_counts(adata, min_nuclei=10)
    assert pb_counts.shape == (36, 200)
    assert int(pb_counts.to_numpy().sum()) == int(adata.layers["counts"].sum())
    assert int(pb_meta["n_nuclei"].sum()) == adata.n_obs
    assert {"donor_id", "cell_class", "condition", "substance", "sex"}.issubset(pb_meta.columns)


def test_scvi_validates_disjoint_splits_before_training(
    synthetic_dlpfc_bundle: tuple[ad.AnnData, pd.DataFrame],
) -> None:
    adata, _ = synthetic_dlpfc_bundle
    with pytest.raises(ValueError, match="overlap"):
        fit_transform_scvi(
            adata,
            train_idx=np.array([0, 1, 2]),
            test_idx=np.array([2, 3]),
            n_latent=8,
        )
