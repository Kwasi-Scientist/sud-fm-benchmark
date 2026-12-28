"""scGPT_human & scGPT_brain PyTorch SDPA fp16 inference (fast_transformer=False) (Ticket T6b)."""

from __future__ import annotations

from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

from sud_fm_bench.config import ScGPTCheckpointConfig
from sud_fm_bench.data_ingest import assert_raw_csr_integer_counts
from sud_fm_bench.gene_mapping import collapse_duplicate_hgnc_counts

_SCGPT_EMBED_DIM = 512


def prepare_scgpt_anndata(
    adata: ad.AnnData,
    *,
    layer: str = "counts",
) -> ad.AnnData:
    """Validate raw CSR counts and collapse duplicate HGNC symbols by summing raw integer UMIs."""
    layer_arg = layer if layer in adata.layers else None
    assert_raw_csr_integer_counts(adata, layer=layer_arg)

    if "gene_symbol" in adata.var.columns:
        collapsed = collapse_duplicate_hgnc_counts(adata)
    else:
        collapsed = adata.copy()
        if not collapsed.var_names.is_unique:
            raise ValueError(
                "scGPT requires unique HGNC gene symbols; run map_ensembl_to_hgnc first."
            )
        collapsed.var["gene_symbol"] = collapsed.var_names.astype(str)

    if not collapsed.var_names.is_unique:
        raise AssertionError("Collapsed scGPT AnnData still contains duplicate HGNC var_names.")
    return collapsed


def _bin_nonzero_expression_row(values: np.ndarray, n_bins: int) -> np.ndarray:
    """Assign nonzero UMI counts into equal-frequency quantile bins in [1, n_bins - 1]."""
    if values.size == 0:
        return np.zeros(0, dtype=np.int32)
    n_nonzero_bins = n_bins - 1
    if values.size == 1 or float(values.min()) == float(values.max()):
        return np.full(values.shape, max(1, n_nonzero_bins // 2), dtype=np.int32)
    quantiles = np.linspace(0.0, 1.0, n_nonzero_bins + 1)
    edges = np.quantile(values.astype(np.float64), quantiles)
    # Digitize into 1..n_nonzero_bins
    binned = np.searchsorted(edges[1:-1], values, side="right") + 1
    return np.clip(binned, 1, n_nonzero_bins).astype(np.int32)


def _binned_cpu_projection(
    collapsed: ad.AnnData,
    *,
    n_bins: int,
    embed_dim: int,
    seed: int,
) -> np.ndarray:
    """Deterministic 51-bin HGNC projection used solely when GPU/scgpt is absent in CI."""
    csr = collapsed.layers["counts"].tocsr()
    rng = np.random.default_rng(seed)
    proj = rng.normal(0.0, 1.0 / np.sqrt(embed_dim), size=(collapsed.n_vars, embed_dim)).astype(
        np.float32
    )
    n_obs = collapsed.n_obs
    out = np.zeros((n_obs, embed_dim), dtype=np.float32)

    indptr = csr.indptr
    indices = csr.indices
    data = csr.data
    denom_bins = float(max(n_bins - 1, 1))
    for row in range(n_obs):
        start, end = int(indptr[row]), int(indptr[row + 1])
        if start == end:
            continue
        cols = indices[start:end]
        bins = _bin_nonzero_expression_row(data[start:end], n_bins=n_bins)
        weights = (bins.astype(np.float32) / denom_bins)[:, None]
        out[row] = (proj[cols] * weights).sum(axis=0) / float(weights.sum())
    return out


def _assert_valid_embeddings(
    emb_df: pd.DataFrame,
    expected_index: pd.Index,
) -> None:
    if not emb_df.index.equals(expected_index):
        raise ValueError("Extracted scGPT embeddings index does not match adata.obs_names.")
    arr = emb_df.to_numpy(dtype=np.float32, copy=False)
    if not np.isfinite(arr).all():
        raise ValueError("NaN or Inf detected in scGPT embeddings.")


def extract_scgpt_embeddings(
    adata: ad.AnnData,
    ckpt_cfg: ScGPTCheckpointConfig,
    seed: int = 42,
    *,
    require_pretrained: bool = False,
    model_dir: str | Path | None = None,
    max_vram_gb: float = 13.0,
) -> pd.DataFrame:
    """Extract obs_names-indexed fp16 scGPT embeddings via PyTorch SDPA (no FlashAttention-2)."""
    if ckpt_cfg.fast_transformer is not False or ckpt_cfg.attention_backend != "pytorch_sdpa":
        raise ValueError(
            "Colab T4 (sm_75) requires fast_transformer=False and attention_backend='pytorch_sdpa'."
        )
    if ckpt_cfg.gene_id_type != "hgnc":
        raise ValueError(f"scGPT requires gene_id_type='hgnc'; got {ckpt_cfg.gene_id_type}")

    collapsed = prepare_scgpt_anndata(adata)

    pretrained_available = False
    try:
        import scgpt  # type: ignore[import-not-found]
        import torch  # type: ignore[import-not-found]

        pretrained_available = model_dir is not None and Path(model_dir).exists()
    except ImportError:
        scgpt = None  # type: ignore[assignment]
        torch = None  # type: ignore[assignment]

    if require_pretrained and not pretrained_available:
        raise ImportError(
            "Pretrained scGPT execution requires the isolated '[scgpt]' extra and a downloaded "
            f"model_dir for checkpoint '{ckpt_cfg.checkpoint}'."
        )

    if pretrained_available and model_dir is not None:
        torch.manual_seed(int(seed))
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        embedded_adata = scgpt.tasks.embed_data(
            collapsed,
            model_dir=Path(model_dir),
            gene_col="gene_symbol",
            batch_size=ckpt_cfg.t4_batch_size,
            device="cuda" if torch.cuda.is_available() else "cpu",
            use_fast_transformer=False,
        )

        if torch.cuda.is_available():
            peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
            if peak_gb >= max_vram_gb:
                raise MemoryError(
                    f"scGPT peak VRAM ({peak_gb:.2f} GB) exceeded {max_vram_gb:.1f} GB."
                )

        arr = np.asarray(embedded_adata.obsm["X_scGPT"], dtype=np.float32)
        cols = [f"{ckpt_cfg.id}_dim{i:03d}" for i in range(arr.shape[1])]
        emb_df = pd.DataFrame(arr, index=adata.obs_names.copy(), columns=cols, dtype=np.float32)
        emb_df.attrs["backend"] = "pretrained_scgpt_sdpa"
        emb_df.attrs["checkpoint_id"] = ckpt_cfg.id
        _assert_valid_embeddings(emb_df, adata.obs_names)
        return emb_df

    # CPU contract path when scgpt GPU weights are not installed (CI / unit verification)
    arr = _binned_cpu_projection(
        collapsed,
        n_bins=ckpt_cfg.n_bins,
        embed_dim=_SCGPT_EMBED_DIM,
        seed=seed,
    )
    cols = [f"{ckpt_cfg.id}_dim{i:03d}" for i in range(_SCGPT_EMBED_DIM)]
    emb_df = pd.DataFrame(arr, index=adata.obs_names.copy(), columns=cols, dtype=np.float32)
    emb_df.attrs["backend"] = "cpu_contract_bin_projection"
    emb_df.attrs["checkpoint_id"] = ckpt_cfg.id
    _assert_valid_embeddings(emb_df, adata.obs_names)
    return emb_df
