"""Donor-level raw-count-sum pseudobulk PyDESeq2 + decoupler CollecTRI TFs (Ticket T5)."""

from __future__ import annotations

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from sud_fm_bench.data_ingest import assert_raw_csr_integer_counts

_DONOR_META_COLS = ("condition", "substance", "cohort_id", "sex", "age", "pmi", "rin")


def aggregate_pseudobulk_counts(
    adata: ad.AnnData,
    *,
    donor_col: str = "donor_id",
    cell_class_col: str = "cell_class",
    min_nuclei: int = 10,
    layer: str = "counts",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Sum sparse CSR raw integer counts per (donor_id, cell_class) with >= min_nuclei."""
    if min_nuclei < 1:
        raise ValueError(f"min_nuclei must be >= 1; got {min_nuclei}.")
    for col in (donor_col, cell_class_col):
        if col not in adata.obs.columns:
            raise ValueError(f"adata.obs is missing required pseudobulk column '{col}'.")

    layer_arg = layer if layer in adata.layers else None
    assert_raw_csr_integer_counts(adata, layer=layer_arg)
    raw_csr = adata.layers[layer] if layer_arg is not None else adata.X

    groups = adata.obs.groupby([donor_col, cell_class_col], observed=True).indices
    sorted_keys = sorted(groups.keys(), key=lambda pair: (str(pair[0]), str(pair[1])))

    passing_keys: list[tuple[str, str]] = []
    passing_indices: list[np.ndarray] = []
    for key in sorted_keys:
        idx = np.asarray(groups[key], dtype=np.int64)
        if idx.size >= min_nuclei:
            passing_keys.append((str(key[0]), str(key[1])))
            passing_indices.append(idx)

    sample_ids = [f"{donor}__{cell_class}" for donor, cell_class in passing_keys]
    if not passing_keys:
        empty_counts = pd.DataFrame(
            np.zeros((0, adata.n_vars), dtype=np.int64),
            index=pd.Index([], name="sample_id"),
            columns=adata.var_names,
        )
        empty_meta = pd.DataFrame(
            columns=[donor_col, cell_class_col, "n_nuclei"],
            index=pd.Index([], name="sample_id"),
        )
        return empty_counts, empty_meta

    # Sparse indicator matrix G: (n_samples, n_obs) -> zero dense allocation on full nuclei matrix
    row_ptr = np.zeros(len(passing_indices) + 1, dtype=np.int64)
    for i, idx in enumerate(passing_indices):
        row_ptr[i + 1] = row_ptr[i] + idx.size
    col_ind = np.concatenate(passing_indices)
    data = np.ones(col_ind.size, dtype=np.int32)
    g_mat = sparse.csr_matrix(
        (data, col_ind, row_ptr),
        shape=(len(passing_indices), adata.n_obs),
        dtype=np.int32,
    )

    pb_csr = (g_mat @ raw_csr).tocsr()
    pb_dense = pb_csr.toarray().astype(np.int64, copy=False)
    pb_counts_df = pd.DataFrame(
        pb_dense,
        index=pd.Index(sample_ids, name="sample_id"),
        columns=adata.var_names,
    )

    present_meta_cols = [c for c in _DONOR_META_COLS if c in adata.obs.columns]
    meta_rows: list[dict[str, object]] = []
    for (donor, cell_class), idx in zip(passing_keys, passing_indices, strict=True):
        row: dict[str, object] = {
            donor_col: donor,
            cell_class_col: cell_class,
            "n_nuclei": int(idx.size),
        }
        first_row = adata.obs.iloc[int(idx[0])]
        for col in present_meta_cols:
            row[col] = first_row[col]
        meta_rows.append(row)

    pb_meta_df = pd.DataFrame(meta_rows, index=pd.Index(sample_ids, name="sample_id"))
    return pb_counts_df, pb_meta_df


def run_pseudobulk_deseq2_and_tfs(
    counts_df: pd.DataFrame,
    meta_df: pd.DataFrame,
    *,
    design_factors: list[str],
    cell_class: str,
    contrast: tuple[str, str, str] = ("condition", "case", "control"),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit PyDESeq2 NB GLM and decoupler CollecTRI ulm TF activities for one cell_class."""
    try:
        from pydeseq2.dds import DeseqDataSet  # type: ignore[import-not-found]
        from pydeseq2.ds import DeseqStats  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "PyDESeq2 is required for run_pseudobulk_deseq2_and_tfs. "
            "Install with: uv sync --extra baselines"
        ) from exc

    mask = meta_df["cell_class"].astype(str) == cell_class
    sub_meta = meta_df.loc[mask].copy()
    sub_counts = counts_df.loc[sub_meta.index].copy()
    if len(sub_meta) < 4:
        raise ValueError(
            f"Need at least 4 pseudobulk donor samples for '{cell_class}'; got {len(sub_meta)}."
        )

    # Auto-create z-scored continuous covariates (age_z, pmi_z) if requested in design_factors
    for base_col in ("age", "pmi", "rin"):
        z_col = f"{base_col}_z"
        if z_col in design_factors and z_col not in sub_meta.columns and base_col in sub_meta:
            vals = sub_meta[base_col].astype(float)
            sd = float(vals.std(ddof=0))
            sub_meta[z_col] = (vals - float(vals.mean())) / (sd if sd > 1e-12 else 1.0)

    nonzero_genes = sub_counts.sum(axis=0) > 0
    sub_counts = sub_counts.loc[:, nonzero_genes]

    dds = DeseqDataSet(
        counts=sub_counts,
        metadata=sub_meta,
        design_factors=design_factors,
        refit_cooks=True,
        quiet=True,
    )
    dds.deseq2()
    stat_res = DeseqStats(dds, contrast=list(contrast), quiet=True)
    stat_res.summary()
    de_df = stat_res.results_df.copy()

    try:
        import decoupler as dc  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "decoupler is required for CollecTRI TF scoring. "
            "Install with: uv sync --extra baselines"
        ) from exc

    collectri = dc.get_collectri(organism="human", split_complexes=False)
    mat = de_df[["stat"]].dropna().T
    tf_acts, tf_pvals = dc.run_ulm(mat=mat, net=collectri, source="source", target="target")
    tf_df = pd.DataFrame(
        {
            "tf_activity": tf_acts.iloc[0],
            "pvalue": tf_pvals.iloc[0],
        }
    ).sort_values("pvalue", ascending=True)
    return de_df, tf_df
