"""Donor-level pooling (l2_mean, 10% trimmed mean, mean) (Ticket T7)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import trim_mean

_DONOR_META_COLS = ("condition", "substance", "cohort_id", "sex", "age", "pmi", "rin")
_VALID_RULES = frozenset({"l2_mean", "trimmed_mean_10pct", "mean"})


def _l2_normalize_rows(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    return np.divide(mat, norms, out=np.zeros_like(mat), where=norms > 1e-12)


def pool_embeddings_by_donor_cell_class(
    embeddings: np.ndarray,
    obs: pd.DataFrame,
    *,
    rule: str = "l2_mean",
    min_nuclei: int = 10,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Aggregate nucleus embeddings to one vector per (donor_id, cell_class) with >= min_nuclei."""
    if rule not in _VALID_RULES:
        raise ValueError(f"Unsupported pooling rule '{rule}'; choose from {sorted(_VALID_RULES)}.")
    if min_nuclei < 1:
        raise ValueError(f"min_nuclei must be >= 1; got {min_nuclei}.")

    emb = np.asarray(embeddings, dtype=np.float64)
    if emb.ndim != 2:
        raise ValueError(f"embeddings must be 2D (n_obs, n_dim); got shape {emb.shape}.")
    if emb.shape[0] != len(obs):
        raise ValueError(
            f"embeddings row count ({emb.shape[0]}) does not match obs length ({len(obs)})."
        )
    for col in ("donor_id", "cell_class"):
        if col not in obs.columns:
            raise ValueError(f"obs is missing required pooling column '{col}'.")

    groups = obs.groupby(["donor_id", "cell_class"], observed=True).indices
    sorted_keys = sorted(groups.keys(), key=lambda pair: (str(pair[0]), str(pair[1])))

    present_meta_cols = [c for c in _DONOR_META_COLS if c in obs.columns]
    pooled_rows: list[np.ndarray] = []
    meta_rows: list[dict[str, object]] = []

    for key in sorted_keys:
        idx = np.asarray(groups[key], dtype=np.int64)
        if idx.size < min_nuclei:
            continue

        sub = emb[idx]
        if rule == "l2_mean":
            vec = _l2_normalize_rows(sub).mean(axis=0)
        elif rule == "trimmed_mean_10pct":
            vec = trim_mean(_l2_normalize_rows(sub), proportiontocut=0.10, axis=0)
        else:
            vec = sub.mean(axis=0)

        pooled_rows.append(vec)
        first_row = obs.iloc[int(idx[0])]
        row_meta: dict[str, object] = {
            "donor_id": str(key[0]),
            "cell_class": str(key[1]),
            "n_nuclei": int(idx.size),
        }
        for col in present_meta_cols:
            row_meta[col] = first_row[col]
        meta_rows.append(row_meta)

    if not pooled_rows:
        empty_arr = np.zeros((0, emb.shape[1]), dtype=np.float32)
        empty_meta = pd.DataFrame(
            columns=["donor_id", "cell_class", "n_nuclei", *present_meta_cols]
        )
        return empty_arr, empty_meta

    pooled_arr = np.vstack(pooled_rows).astype(np.float32)
    meta_df = pd.DataFrame(meta_rows).reset_index(drop=True)
    return pooled_arr, meta_df
