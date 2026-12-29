"""Pinned GENCODE v47 Ensembl<->HGNC mapping and dual-FM vocabulary audit (Ticket T3)."""

from __future__ import annotations

from dataclasses import dataclass

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse


@dataclass(frozen=True)
class GeneMappingAudit:
    n_input_genes: int
    n_mapped_ensembl: int
    n_unmapped_genes: int
    n_duplicate_hgnc_groups: int
    vocab_overlap: dict[str, int]


def strip_ensembl_version(ensembl_id: str) -> str:
    """Strip GENCODE version suffix (e.g., ENSG00000104884.15 -> ENSG00000104884)."""
    cleaned = str(ensembl_id).strip()
    if "." in cleaned:
        return cleaned.split(".", 1)[0]
    return cleaned


def _compute_log1p_cp10k_csr(counts_csr: sparse.csr_matrix) -> sparse.csr_matrix:
    """Compute log1p(CP10k) normalization strictly in sparse CSR float32."""
    counts_f32 = counts_csr.astype(np.float32, copy=True)
    lib_sizes = np.asarray(counts_f32.sum(axis=1)).ravel().astype(np.float32)
    scale = np.divide(
        10_000.0,
        lib_sizes,
        out=np.zeros_like(lib_sizes, dtype=np.float32),
        where=lib_sizes > 0,
    )
    x_norm = (sparse.diags(scale, format="csr") @ counts_f32).tocsr()
    x_norm.data = np.log1p(x_norm.data)
    return x_norm


def map_ensembl_to_hgnc(
    adata: ad.AnnData,
    gencode_table: pd.DataFrame,
    fm_vocabs: dict[str, set[str]] | None = None,
) -> tuple[ad.AnnData, GeneMappingAudit]:
    """Attach pinned HGNC symbols and FM vocabulary flags while keeping unique Ensembl var_names."""
    if "ensembl_id" not in gencode_table.columns or "gene_symbol" not in gencode_table.columns:
        raise ValueError("gencode_table must contain 'ensembl_id' and 'gene_symbol' columns.")

    mapped = adata.copy()
    stripped_var_ids = [strip_ensembl_version(gene_id) for gene_id in mapped.var_names]
    if len(set(stripped_var_ids)) != len(stripped_var_ids):
        raise ValueError(
            "Version-stripped Ensembl IDs in adata.var_names are not unique; "
            "deduplicate Ensembl IDs before HGNC mapping."
        )

    ref = gencode_table.copy()
    ref["ensembl_id"] = ref["ensembl_id"].map(strip_ensembl_version)
    ref = ref.drop_duplicates(subset=["ensembl_id"], keep="first").set_index("ensembl_id")

    mapped.var_names = pd.Index(stripped_var_ids, name="ensembl_id")
    mapped.var["ensembl_id"] = stripped_var_ids

    aligned = ref.reindex(stripped_var_ids)
    mapped_mask = aligned["gene_symbol"].notna() & (
        aligned["gene_symbol"].astype(str).str.strip() != ""
    )
    mapped.var["gene_symbol"] = (
        aligned["gene_symbol"].astype("object").fillna("").astype(str).to_numpy()
    )
    if "gene_biotype" in aligned.columns:
        mapped.var["gene_biotype"] = (
            aligned["gene_biotype"].astype("object").fillna("unknown").astype(str).to_numpy()
        )
    mapped.var["is_mapped_ensembl"] = mapped_mask.to_numpy(dtype=bool)
    mapped.var["is_mt"] = (
        mapped.var["gene_symbol"].astype(str).str.upper().str.startswith("MT-").to_numpy()
    )

    valid_symbols = mapped.var.loc[mapped.var["is_mapped_ensembl"], "gene_symbol"]
    symbol_counts = valid_symbols.value_counts()
    n_dup_groups = int((symbol_counts > 1).sum())

    vocab_overlap: dict[str, int] = {}
    if fm_vocabs:
        for fm_name, vocab_set in fm_vocabs.items():
            # Auto-detect whether vocabulary uses Ensembl IDs (Geneformer) or HGNC symbols (scGPT)
            is_ensembl_vocab = any(str(tok).startswith("ENSG") for tok in vocab_set)
            if is_ensembl_vocab:
                normalized_vocab = {strip_ensembl_version(tok) for tok in vocab_set}
                in_vocab = mapped.var["ensembl_id"].isin(normalized_vocab)
            else:
                in_vocab = mapped.var["gene_symbol"].isin(vocab_set)
            mapped.var[f"in_vocab_{fm_name}"] = in_vocab.to_numpy(dtype=bool)
            vocab_overlap[fm_name] = int(in_vocab.sum())

    n_input = int(mapped.n_vars)
    n_mapped = int(mapped_mask.sum())
    audit = GeneMappingAudit(
        n_input_genes=n_input,
        n_mapped_ensembl=n_mapped,
        n_unmapped_genes=n_input - n_mapped,
        n_duplicate_hgnc_groups=n_dup_groups,
        vocab_overlap=vocab_overlap,
    )
    return mapped, audit


def deduplicate_ensembl_features(
    counts_csr: sparse.csr_matrix,
    raw_ensembl_ids: list[str],
    raw_gene_symbols: list[str],
) -> tuple[sparse.csr_matrix, pd.DataFrame]:
    """Strip Ensembl versions and sum sparse CSR raw integer counts across PAR_Y/duplicate IDs."""
    if not sparse.isspmatrix_csr(counts_csr):
        counts_csr = counts_csr.tocsr()
    if counts_csr.shape[1] != len(raw_ensembl_ids) or len(raw_ensembl_ids) != len(raw_gene_symbols):
        raise ValueError("counts_csr columns, raw_ensembl_ids, and raw_gene_symbols must align.")

    stripped = np.array([strip_ensembl_version(e) for e in raw_ensembl_ids], dtype=object)
    unique_ids, inverse = np.unique(stripped, return_inverse=True)

    if len(unique_ids) == len(stripped):
        var_df = pd.DataFrame(
            {
                "ensembl_id": stripped.astype(str),
                "gene_symbol": [str(s) for s in raw_gene_symbols],
                "is_mt": [str(s).upper().startswith("MT-") for s in raw_gene_symbols],
            },
            index=pd.Index(stripped.astype(str), name="ensembl_id"),
        )
        return counts_csr.astype(np.int32, copy=False), var_df

    first_pos = np.empty(len(unique_ids), dtype=np.int64)
    for col_idx in range(len(stripped) - 1, -1, -1):
        first_pos[inverse[col_idx]] = col_idx
    order = np.argsort(first_pos, kind="mergesort")
    ordered_ids = unique_ids[order].astype(str)
    ordered_symbols = [str(raw_gene_symbols[int(first_pos[i])]) for i in order]

    remap = np.empty(len(order), dtype=np.int64)
    remap[order] = np.arange(len(order), dtype=np.int64)
    col_targets = remap[inverse]

    g_mat = sparse.csr_matrix(
        (
            np.ones(len(stripped), dtype=np.int32),
            (np.arange(len(stripped), dtype=np.int64), col_targets),
        ),
        shape=(len(stripped), len(ordered_ids)),
        dtype=np.int32,
    )
    dedup_counts = (counts_csr.astype(np.int32) @ g_mat).tocsr().astype(np.int32)
    dedup_counts.eliminate_zeros()
    var_df = pd.DataFrame(
        {
            "ensembl_id": ordered_ids,
            "gene_symbol": ordered_symbols,
            "is_mt": [sym.upper().startswith("MT-") for sym in ordered_symbols],
        },
        index=pd.Index(ordered_ids, name="ensembl_id"),
    )
    return dedup_counts, var_df


def collapse_duplicate_hgnc_counts(adata: ad.AnnData) -> ad.AnnData:
    """Sum raw CSR integer counts across Ensembl IDs sharing the same HGNC symbol for scGPT."""
    if "gene_symbol" not in adata.var.columns:
        raise ValueError("adata.var must contain 'gene_symbol'; run map_ensembl_to_hgnc first.")

    raw_mat = adata.layers.get("counts", adata.X)
    if not sparse.isspmatrix_csr(raw_mat):
        raise ValueError("collapse_duplicate_hgnc_counts requires sparse CSR raw counts.")

    symbols = (
        adata.var["gene_symbol"].astype("object").fillna("").astype(str).str.strip().to_numpy()
    )
    valid_indices = np.flatnonzero(symbols != "")
    if len(valid_indices) == 0:
        raise ValueError("No valid non-empty HGNC gene_symbol entries to collapse.")

    valid_symbols = symbols[valid_indices]
    # Preserve deterministic first-appearance ordering of unique HGNC symbols
    unique_symbols, inverse = np.unique(valid_symbols, return_inverse=True)
    first_pos = np.empty(len(unique_symbols), dtype=np.int64)
    for col_idx in range(len(valid_symbols) - 1, -1, -1):
        first_pos[inverse[col_idx]] = col_idx
    order = np.argsort(first_pos, kind="mergesort")
    ordered_symbols = unique_symbols[order]

    remap = np.empty(len(order), dtype=np.int64)
    remap[order] = np.arange(len(order), dtype=np.int64)
    col_targets = remap[inverse]

    # Build sparse aggregation matrix G: (n_orig_genes, n_unique_symbols)
    g_mat = sparse.csr_matrix(
        (
            np.ones(len(valid_indices), dtype=np.int32),
            (valid_indices, col_targets),
        ),
        shape=(adata.n_vars, len(ordered_symbols)),
        dtype=np.int32,
    )

    collapsed_counts = (raw_mat.astype(np.int32) @ g_mat).tocsr().astype(np.int32)
    collapsed_counts.eliminate_zeros()
    x_norm = _compute_log1p_cp10k_csr(collapsed_counts)

    ensembl_series = (
        adata.var["ensembl_id"].astype(str).to_numpy()
        if "ensembl_id" in adata.var.columns
        else adata.var_names.astype(str).to_numpy()
    )
    grouped_ensembl: list[list[str]] = [[] for _ in range(len(ordered_symbols))]
    for orig_idx, target_idx in zip(valid_indices, col_targets, strict=True):
        grouped_ensembl[int(target_idx)].append(ensembl_series[int(orig_idx)])

    collapsed_var = pd.DataFrame(
        {
            "gene_symbol": ordered_symbols,
            "ensembl_ids": [";".join(ids) for ids in grouped_ensembl],
            "n_collapsed_ensembl": [len(ids) for ids in grouped_ensembl],
            "is_mt": [sym.upper().startswith("MT-") for sym in ordered_symbols],
        },
        index=pd.Index(ordered_symbols, name="gene_symbol"),
    )

    collapsed = ad.AnnData(
        X=x_norm,
        obs=adata.obs.copy(),
        var=collapsed_var,
        uns=dict(adata.uns),
    )
    collapsed.layers["counts"] = collapsed_counts
    return collapsed
