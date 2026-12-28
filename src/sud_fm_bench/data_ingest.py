"""Sparse CSR raw count validation, HIV/DLPFC exclusion guards, and cohort ingest (Ticket T3)."""

from __future__ import annotations

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from sud_fm_bench.config import QCConfig

_HIV_NEGATIVE_TOKENS = frozenset({"negative", "neg", "hiv-", "hiv_negative", "false", "0"})


class CohortExclusionError(ValueError):
    """Raised when forbidden donors (HIV+, non-cortical) or non-integer counts violate ADR-001."""


def assert_raw_csr_integer_counts(adata: ad.AnnData, layer: str | None = None) -> None:
    """Assert matrix is sparse CSR with strictly nonnegative integer UMI counts."""
    if layer is not None:
        if layer not in adata.layers:
            raise CohortExclusionError(f"Expected raw count layer '{layer}' not found in adata.")
        mat = adata.layers[layer]
    else:
        mat = adata.X

    if not sparse.isspmatrix_csr(mat):
        raise CohortExclusionError(
            f"Raw UMI counts must be scipy.sparse.csr_matrix; got {type(mat).__name__}."
        )

    if not np.issubdtype(mat.dtype, np.integer):
        raise CohortExclusionError(
            f"Raw UMI counts must have an integer dtype (e.g., int32); got {mat.dtype}."
        )

    if mat.nnz > 0 and int(mat.data.min()) < 0:
        raise CohortExclusionError(
            f"Raw UMI counts must be strictly nonnegative; found min={int(mat.data.min())}."
        )


def _is_hiv_negative(value: object) -> bool:
    if value is None or pd.isna(value):
        return False
    return str(value).strip().lower() in _HIV_NEGATIVE_TOKENS


def filter_donors_with_audit(
    adata: ad.AnnData,
    qc_cfg: QCConfig,
) -> tuple[ad.AnnData, pd.DataFrame]:
    """Exclude HIV+ and out-of-region donors, returning filtered AnnData and an audit table."""
    required_cols = {"donor_id", "hiv_status", "brain_region"}
    missing = required_cols - set(adata.obs.columns)
    if missing:
        raise CohortExclusionError(
            f"adata.obs is missing required ADR-001 donor guard columns: {sorted(missing)}"
        )

    allowed_regions = {r.strip() for r in qc_cfg.allowed_primary_regions}
    obs = adata.obs

    hiv_ok = (
        obs["hiv_status"].map(_is_hiv_negative).to_numpy(dtype=bool)
        if qc_cfg.require_hiv_negative
        else np.ones(adata.n_obs, dtype=bool)
    )
    region_clean = obs["brain_region"].astype("object").fillna("").astype(str).str.strip()
    region_ok = region_clean.isin(allowed_regions).to_numpy(dtype=bool)
    keep_mask = hiv_ok & region_ok

    audit_rows: list[dict[str, object]] = []
    if not np.all(keep_mask):
        excluded_obs = obs.loc[~keep_mask].copy()
        excluded_obs["_hiv_ok"] = hiv_ok[~keep_mask]
        excluded_obs["_region_ok"] = region_ok[~keep_mask]
        for donor_id, grp in excluded_obs.groupby("donor_id", observed=True):
            reasons: list[str] = []
            if not bool(grp["_hiv_ok"].all()):
                reasons.append("hiv_not_negative")
            if not bool(grp["_region_ok"].all()):
                reasons.append("brain_region_excluded")
            audit_rows.append(
                {
                    "donor_id": str(donor_id),
                    "n_nuclei_excluded": int(len(grp)),
                    "hiv_status": ",".join(sorted(grp["hiv_status"].astype(str).unique())),
                    "brain_region": ",".join(sorted(grp["brain_region"].astype(str).unique())),
                    "exclusion_reason": ";".join(reasons),
                }
            )

    audit_df = pd.DataFrame(
        audit_rows,
        columns=["donor_id", "n_nuclei_excluded", "hiv_status", "brain_region", "exclusion_reason"],
    )
    filtered = adata[keep_mask].copy()
    return filtered, audit_df
