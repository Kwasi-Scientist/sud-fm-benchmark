"""Training-donor-only HVG + PCA linear baseline (Ticket T5)."""

from __future__ import annotations

import anndata as ad
import numpy as np
from scipy import sparse
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


def _select_hvgs_train_only(
    mat_train: sparse.spmatrix | np.ndarray,
    var_names: list[str],
    n_top_hvgs: int,
) -> list[int]:
    """Select top-N HVGs via log-mean/variance-stabilized dispersion strictly on train_idx."""
    n_genes = len(var_names)
    k = min(int(n_top_hvgs), n_genes)
    if k <= 0:
        raise ValueError(f"n_top_hvgs must be positive; got {n_top_hvgs}.")
    if k == n_genes:
        return list(range(n_genes))

    if sparse.issparse(mat_train):
        csr = mat_train.tocsr().astype(np.float64, copy=False)
        mean = np.asarray(csr.mean(axis=0)).ravel()
        mean_sq = np.asarray(csr.power(2).mean(axis=0)).ravel()
        var = np.maximum(mean_sq - mean**2, 0.0)
    else:
        arr = np.asarray(mat_train, dtype=np.float64)
        mean = arr.mean(axis=0)
        var = arr.var(axis=0)

    # Fit smooth quadratic trend in log10(var) ~ log10(mean) on expressed genes (Seurat-v3 style)
    expressed = (mean > 0.0) & (var > 0.0)
    score = np.full(n_genes, -np.inf, dtype=np.float64)
    if int(expressed.sum()) >= 3:
        log_m = np.log10(mean[expressed])
        log_v = np.log10(var[expressed])
        deg = 2 if np.unique(log_m).size >= 3 else 1
        coeffs = np.polyfit(log_m, log_v, deg=deg)
        expected_var = np.power(10.0, np.polyval(coeffs, log_m))
        score[expressed] = var[expressed] / np.maximum(expected_var, 1e-12)
    else:
        score = var

    # Deterministic tie-breaking by original gene index
    gene_indices = np.arange(n_genes, dtype=np.int64)
    order = np.lexsort((gene_indices, -score))
    return [int(i) for i in order[:k]]


def _canonicalize_pca_signs(
    components: np.ndarray,
    z_train: np.ndarray,
    z_test: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Fix SVD sign ambiguity so PCA projections are deterministic across BLAS backends."""
    max_abs_cols = np.argmax(np.abs(components), axis=1)
    signs = np.sign(components[np.arange(components.shape[0]), max_abs_cols])
    signs = np.where(signs == 0.0, 1.0, signs)
    return z_train * signs, z_test * signs


def fit_transform_hvg_pca(
    adata: ad.AnnData,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    n_top_hvgs: int = 3000,
    n_comps: int = 50,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Select HVGs and fit PCA strictly on train_idx, then project test_idx."""
    tr_idx = np.asarray(train_idx, dtype=np.int64)
    te_idx = np.asarray(test_idx, dtype=np.int64)
    if tr_idx.size == 0 or te_idx.size == 0:
        raise ValueError("train_idx and test_idx must both be non-empty.")
    if np.intersect1d(tr_idx, te_idx).size > 0:
        raise ValueError("Leakage detected: train_idx and test_idx overlap.")

    # 1. HVG selection strictly on training raw counts (or X if counts absent)
    hvg_source = adata.layers.get("counts", adata.X)
    var_names = [str(g) for g in adata.var_names]
    hvg_col_idx = _select_hvgs_train_only(hvg_source[tr_idx], var_names, n_top_hvgs)
    hvg_names = [var_names[i] for i in hvg_col_idx]

    # 2. Slice log-normalized X on selected HVGs only (avoids dense blowup on full transcriptome)
    x_tr_raw = adata.X[tr_idx][:, hvg_col_idx]
    x_te_raw = adata.X[te_idx][:, hvg_col_idx]
    x_tr = x_tr_raw.toarray() if sparse.issparse(x_tr_raw) else np.asarray(x_tr_raw)
    x_te = x_te_raw.toarray() if sparse.issparse(x_te_raw) else np.asarray(x_te_raw)
    x_tr = np.asarray(x_tr, dtype=np.float64)
    x_te = np.asarray(x_te, dtype=np.float64)

    # 3. Fit StandardScaler & deterministic full-SVD PCA strictly on train_idx
    scaler = StandardScaler(with_mean=True, with_std=True)
    x_tr_scaled = scaler.fit_transform(x_tr)
    x_te_scaled = scaler.transform(x_te)

    max_comps = min(int(n_comps), x_tr_scaled.shape[0], x_tr_scaled.shape[1])
    if max_comps < 1:
        raise ValueError(f"n_comps must be >= 1; got {n_comps}.")

    pca = PCA(n_components=max_comps, svd_solver="full", random_state=seed)
    z_tr = pca.fit_transform(x_tr_scaled)
    z_te = pca.transform(x_te_scaled)
    z_tr, z_te = _canonicalize_pca_signs(pca.components_, z_tr, z_te)

    return z_tr.astype(np.float32), z_te.astype(np.float32), hvg_names
