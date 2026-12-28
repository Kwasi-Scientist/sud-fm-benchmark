"""Post-mortem snRNA-seq QC, per-donor MAD audit, cell-class harmonization, and subsampling (T3)."""

from __future__ import annotations

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from sud_fm_bench.config import CellTypeHarmonizationConfig, QCConfig, SubsamplingConfig
from sud_fm_bench.data_ingest import assert_raw_csr_integer_counts, filter_donors_with_audit

_MAD_NORMAL_SCALE = 1.4826


def _mad_outlier_flags(values: np.ndarray, k: float) -> np.ndarray:
    """Flag values more than k normal-consistent MADs from the median."""
    if values.size == 0:
        return np.zeros(0, dtype=bool)
    med = float(np.median(values))
    mad = float(np.median(np.abs(values - med))) * _MAD_NORMAL_SCALE
    if mad <= 1e-12:
        return np.zeros(values.shape, dtype=bool)
    return np.abs(values - med) > (k * mad)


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


def _harmonize_cell_classes(
    obs: pd.DataFrame,
    harm_cfg: CellTypeHarmonizationConfig,
) -> pd.Series:
    """Map author cell-type labels into canonical cortical classes; fail on unmapped labels."""
    source_col = "author_cell_type" if "author_cell_type" in obs.columns else "cell_class"
    if source_col not in obs.columns:
        raise ValueError("adata.obs must contain 'author_cell_type' or 'cell_class'.")

    exact_lookup: dict[str, str] = {}
    lower_lookup: dict[str, str] = {}
    for canonical in harm_cfg.canonical_classes:
        exact_lookup[canonical] = canonical
        lower_lookup[canonical.lower()] = canonical
    for canonical, alias_list in harm_cfg.aliases.items():
        for alias in alias_list:
            exact_lookup[alias] = canonical
            lower_lookup[alias.lower()] = canonical

    raw_labels = obs[source_col].astype("object").fillna("").astype(str).str.strip()
    mapped: list[str] = []
    unmapped: set[str] = set()
    for label in raw_labels:
        if label in exact_lookup:
            mapped.append(exact_lookup[label])
        elif label.lower() in lower_lookup:
            mapped.append(lower_lookup[label.lower()])
        else:
            unmapped.add(label)
            mapped.append("")

    if unmapped:
        raise ValueError(
            f"Unmapped cell-type labels encountered during harmonization: {sorted(unmapped)}"
        )
    return pd.Series(mapped, index=obs.index, name="cell_class", dtype="object")


def compute_qc_and_filter(
    adata: ad.AnnData,
    qc_cfg: QCConfig,
    harm_cfg: CellTypeHarmonizationConfig,
    seed: int = 42,
) -> tuple[ad.AnnData, pd.DataFrame]:
    """Run QC thresholds, per-donor 3-MAD diagnostics, cell-class mapping, and CSR normalization."""
    layer_name = "counts" if "counts" in adata.layers else None
    assert_raw_csr_integer_counts(adata, layer=layer_name)

    # 1. Enforce ADR-001 HIV-negative & cortical region donor guards first
    guarded, donor_exclusion_audit = filter_donors_with_audit(adata, qc_cfg)
    raw_counts = guarded.layers.get("counts", guarded.X)
    if not sparse.isspmatrix_csr(raw_counts):
        raw_counts = raw_counts.tocsr()

    # 2. Sparse per-nucleus QC metrics (zero dense conversion)
    n_counts = np.asarray(raw_counts.sum(axis=1)).ravel().astype(np.int64)
    n_genes = np.asarray((raw_counts > 0).sum(axis=1)).ravel().astype(np.int64)

    if "is_mt" in guarded.var.columns:
        mt_mask = guarded.var["is_mt"].to_numpy(dtype=bool)
    elif "gene_symbol" in guarded.var.columns:
        mt_mask = (
            guarded.var["gene_symbol"]
            .astype("object")
            .fillna("")
            .astype(str)
            .str.upper()
            .str.startswith("MT-")
        ).to_numpy(dtype=bool)
    else:
        mt_mask = guarded.var_names.astype(str).str.upper().str.startswith("MT-").to_numpy()

    if mt_mask.any():
        mt_counts = np.asarray(raw_counts[:, mt_mask].sum(axis=1)).ravel().astype(np.float64)
    else:
        mt_counts = np.zeros(guarded.n_obs, dtype=np.float64)

    pct_counts_mt = np.divide(
        100.0 * mt_counts,
        n_counts.astype(np.float64),
        out=np.zeros(guarded.n_obs, dtype=np.float64),
        where=n_counts > 0,
    )

    guarded.obs["n_counts"] = n_counts
    guarded.obs["n_genes"] = n_genes
    guarded.obs["pct_counts_mt"] = pct_counts_mt

    # 3. Per-donor k-MAD diagnostic audit (Refinement #1: audit only, preserves microglia)
    mad_counts = np.zeros(guarded.n_obs, dtype=bool)
    mad_genes = np.zeros(guarded.n_obs, dtype=bool)
    mad_mt = np.zeros(guarded.n_obs, dtype=bool)
    log_counts = np.log1p(n_counts.astype(np.float64))
    log_genes = np.log1p(n_genes.astype(np.float64))

    for _, idx in guarded.obs.groupby("donor_id", observed=True).indices.items():
        pos = np.asarray(idx, dtype=np.int64)
        mad_counts[pos] = _mad_outlier_flags(log_counts[pos], qc_cfg.per_donor_mad_audit_k)
        mad_genes[pos] = _mad_outlier_flags(log_genes[pos], qc_cfg.per_donor_mad_audit_k)
        mad_mt[pos] = _mad_outlier_flags(pct_counts_mt[pos], qc_cfg.per_donor_mad_audit_k)

    mad_any = mad_counts | mad_genes | mad_mt
    guarded.obs["mad_outlier_counts"] = mad_counts
    guarded.obs["mad_outlier_genes"] = mad_genes
    guarded.obs["mad_outlier_mt"] = mad_mt
    guarded.obs["mad_outlier_any"] = mad_any

    # 4. Apply hard QC thresholds
    cell_keep = (
        (n_genes >= qc_cfg.min_genes)
        & (n_genes <= qc_cfg.max_genes)
        & (n_counts >= qc_cfg.min_counts)
        & (pct_counts_mt <= qc_cfg.max_pct_mt)
    )
    filtered = guarded[cell_keep].copy()

    # 5. Filter genes below min_cells_per_gene on passing nuclei
    kept_counts = filtered.layers.get("counts", filtered.X)
    cells_per_gene = np.asarray((kept_counts > 0).sum(axis=0)).ravel()
    gene_keep = cells_per_gene >= qc_cfg.min_cells_per_gene
    filtered = filtered[:, gene_keep].copy()

    # 6. Harmonize cell classes strictly against canonical taxonomy
    filtered.obs["cell_class"] = _harmonize_cell_classes(filtered.obs, harm_cfg)

    # 7. Preserve integer CSR raw counts and compute sparse float32 log1p(CP10k) in X
    final_counts = filtered.layers.get("counts", filtered.X).tocsr()
    final_counts = final_counts.astype(np.int32, copy=False)
    filtered.layers["counts"] = final_counts
    filtered.X = _compute_log1p_cp10k_csr(final_counts)

    filtered.uns["qc_seed"] = int(seed)
    filtered.uns["qc_thresholds"] = {
        "min_genes": qc_cfg.min_genes,
        "max_genes": qc_cfg.max_genes,
        "min_counts": qc_cfg.min_counts,
        "max_pct_mt": qc_cfg.max_pct_mt,
        "per_donor_mad_audit_k": qc_cfg.per_donor_mad_audit_k,
        "min_cells_per_gene": qc_cfg.min_cells_per_gene,
    }
    filtered.uns["n_excluded_donors_adr001"] = int(len(donor_exclusion_audit))

    # 8. Build per-donor QC summary table
    summary_rows: list[dict[str, object]] = []
    for donor_id, grp in guarded.obs.groupby("donor_id", observed=True):
        donor_pass = filtered.obs.loc[filtered.obs["donor_id"] == donor_id]
        summary_rows.append(
            {
                "donor_id": str(donor_id),
                "n_nuclei_raw": int(len(grp)),
                "n_nuclei_pass": int(len(donor_pass)),
                "n_mad_flagged": int(grp["mad_outlier_any"].sum()),
                "median_genes": float(donor_pass["n_genes"].median()) if len(donor_pass) else 0.0,
                "median_counts": float(donor_pass["n_counts"].median()) if len(donor_pass) else 0.0,
                "median_pct_mt": float(donor_pass["pct_counts_mt"].median())
                if len(donor_pass)
                else 0.0,
                "n_genes_retained": int(filtered.n_vars),
            }
        )
    qc_summary_df = pd.DataFrame(summary_rows)
    return filtered, qc_summary_df


def donor_balanced_subsample(
    adata: ad.AnnData,
    sub_cfg: SubsamplingConfig,
    seed: int = 42,
) -> ad.AnnData:
    """Subsample to max_total_nuclei while preserving min_per_donor_cell_class floor."""
    if adata.n_obs <= sub_cfg.max_total_nuclei:
        return adata.copy()

    rng = np.random.default_rng(seed)
    groups = adata.obs.groupby(["donor_id", "cell_class"], observed=True).indices
    sorted_keys = sorted(groups.keys(), key=lambda pair: (str(pair[0]), str(pair[1])))
    group_arrays = [np.asarray(groups[k], dtype=np.int64) for k in sorted_keys]
    sizes = np.array([len(arr) for arr in group_arrays], dtype=np.int64)

    target = int(sub_cfg.max_total_nuclei)
    floor = int(sub_cfg.min_per_donor_cell_class)

    # First pass: guarantee floor per (donor_id, cell_class)
    alloc = np.minimum(sizes, floor)
    if int(alloc.sum()) > target:
        # Budget smaller than sum of floors: allocate proportionally across strata
        weights = alloc / alloc.sum()
        alloc = np.floor(weights * target).astype(np.int64)
        remainder = target - int(alloc.sum())
        if remainder > 0:
            order = np.argsort(-(weights * target - alloc), kind="mergesort")
            for idx in order[:remainder]:
                alloc[idx] += 1
    else:
        # Second pass: distribute remaining budget proportionally to spare capacity
        spare = sizes - alloc
        remaining = target - int(alloc.sum())
        if remaining > 0 and int(spare.sum()) > 0:
            extra_raw = remaining * (spare / spare.sum())
            extra = np.minimum(spare, np.floor(extra_raw).astype(np.int64))
            alloc += extra
            leftover = target - int(alloc.sum())
            if leftover > 0:
                spare_after = sizes - alloc
                frac = np.where(spare_after > 0, extra_raw - extra, -1.0)
                order = np.argsort(-frac, kind="mergesort")
                for idx in order:
                    if leftover == 0:
                        break
                    if spare_after[idx] > 0:
                        alloc[idx] += 1
                        leftover -= 1

    selected_parts: list[np.ndarray] = []
    for arr, take in zip(group_arrays, alloc, strict=True):
        if take <= 0:
            continue
        if take >= len(arr):
            selected_parts.append(arr)
        else:
            chosen = rng.choice(arr, size=int(take), replace=False)
            selected_parts.append(chosen)

    selected_idx = np.sort(np.concatenate(selected_parts))
    return adata[selected_idx].copy()
