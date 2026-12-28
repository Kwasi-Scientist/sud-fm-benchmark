"""Training-donor-only scVI (NB likelihood) + scArches query projection (Ticket T5)."""

from __future__ import annotations

import anndata as ad
import numpy as np

from sud_fm_bench.data_ingest import assert_raw_csr_integer_counts


def fit_transform_scvi(
    adata: ad.AnnData,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    *,
    n_latent: int = 20,
    batch_key: str = "library_id",
    gene_likelihood: str = "nb",
    seed: int = 42,
    max_epochs: int = 100,
    query_epochs: int = 50,
    layer: str = "counts",
) -> tuple[np.ndarray, np.ndarray]:
    """Train scVI on train_idx raw counts (no disease label) and map test_idx via scArches."""
    tr_idx = np.asarray(train_idx, dtype=np.int64)
    te_idx = np.asarray(test_idx, dtype=np.int64)
    if tr_idx.size == 0 or te_idx.size == 0:
        raise ValueError("train_idx and test_idx must both be non-empty.")
    if np.intersect1d(tr_idx, te_idx).size > 0:
        raise ValueError("Leakage detected: train_idx and test_idx overlap.")

    layer_arg = layer if layer in adata.layers else None
    assert_raw_csr_integer_counts(adata, layer=layer_arg)

    try:
        import scvi  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "scvi-tools is required for fit_transform_scvi. "
            "Install the isolated scvi extra: uv sync --extra scvi"
        ) from exc

    scvi.settings.seed = int(seed)

    train_adata = adata[tr_idx].copy()
    test_adata = adata[te_idx].copy()
    use_batch = batch_key if batch_key in adata.obs.columns else None

    # Train strictly unsupervised on training donors (disease label never passed to scVI)
    scvi.model.SCVI.setup_anndata(
        train_adata,
        layer=layer_arg,
        batch_key=use_batch,
    )
    ref_model = scvi.model.SCVI(
        train_adata,
        n_latent=int(n_latent),
        gene_likelihood=gene_likelihood,
        encode_covariates=True,
        deeply_inject_covariates=False,
        use_layer_norm="both",
        use_batch_norm="none",
    )
    ref_model.train(max_epochs=int(max_epochs), early_stopping=True)
    z_train = ref_model.get_latent_representation(train_adata)

    # Project held-out test donors via scArches with frozen reference weights
    scvi.model.SCVI.prepare_query_anndata(test_adata, ref_model)
    query_model = scvi.model.SCVI.load_query_data(test_adata, ref_model)
    query_model.train(
        max_epochs=int(query_epochs),
        plan_kwargs={"weight_decay": 0.0},
    )
    z_test = query_model.get_latent_representation(test_adata)

    return np.asarray(z_train, dtype=np.float32), np.asarray(z_test, dtype=np.float32)
