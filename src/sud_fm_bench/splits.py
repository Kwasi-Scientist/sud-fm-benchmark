"""Leakage-free donor-level StratifiedGroupKFold, naive ablation, and permutations (Ticket T4)."""

from __future__ import annotations

from dataclasses import dataclass

import anndata as ad
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold


@dataclass(frozen=True)
class FoldSplit:
    fold: int
    train_idx: np.ndarray
    test_idx: np.ndarray
    train_donors: frozenset[str]
    test_donors: frozenset[str]


def validate_donor_uniqueness(adata: ad.AnnData) -> None:
    """Assert each donor_id maps to exactly one (cohort_id, substance, condition)."""
    required = {"donor_id", "condition"}
    missing = required - set(adata.obs.columns)
    if missing:
        raise ValueError(f"adata.obs is missing required split columns: {sorted(missing)}")

    donor_series = adata.obs["donor_id"]
    if donor_series.isna().any() or (donor_series.astype(str).str.strip() == "").any():
        raise ValueError("adata.obs['donor_id'] contains missing or empty values.")

    check_cols = [c for c in ("cohort_id", "substance", "condition") if c in adata.obs.columns]
    grouped = adata.obs.groupby("donor_id", observed=True)[check_cols].nunique(dropna=False)
    conflicts = grouped[(grouped > 1).any(axis=1)]
    if not conflicts.empty:
        offending = sorted(str(d) for d in conflicts.index.tolist())
        raise ValueError(f"Donors map to multiple metadata labels across {check_cols}: {offending}")


def build_donor_cv_splits(
    adata: ad.AnnData,
    n_splits: int = 5,
    small_cohort_threshold: int = 15,
    small_cohort_folds: int = 4,
    seed: int = 42,
) -> list[FoldSplit]:
    """Build strict donor-level stratified K-fold splits with guaranteed zero donor overlap."""
    if n_splits < 2:
        raise ValueError(f"n_splits must be >= 2; got {n_splits}.")

    validate_donor_uniqueness(adata)

    donor_table = (
        adata.obs[["donor_id", "condition"]]
        .drop_duplicates(subset=["donor_id"])
        .assign(donor_id=lambda df: df["donor_id"].astype(str))
        .sort_values("donor_id", kind="mergesort")
        .reset_index(drop=True)
    )

    n_donors = len(donor_table)
    effective_splits = (
        min(n_splits, small_cohort_folds) if n_donors < small_cohort_threshold else n_splits
    )
    if effective_splits < 2:
        raise ValueError(f"Effective CV folds must be >= 2; got {effective_splits}.")

    class_counts = donor_table["condition"].value_counts()
    min_class_count = int(class_counts.min())
    if min_class_count < effective_splits:
        raise ValueError(
            f"Cannot form {effective_splits} stratified donor folds when smallest condition "
            f"class has only {min_class_count} donors."
        )

    skf = StratifiedKFold(n_splits=effective_splits, shuffle=True, random_state=seed)
    donor_ids = donor_table["donor_id"].to_numpy()
    donor_conds = donor_table["condition"].astype(str).to_numpy()
    obs_donors = adata.obs["donor_id"].astype(str).to_numpy()

    splits: list[FoldSplit] = []
    for fold_idx, (tr_d_idx, te_d_idx) in enumerate(skf.split(donor_ids, donor_conds)):
        train_donors = frozenset(str(d) for d in donor_ids[tr_d_idx])
        test_donors = frozenset(str(d) for d in donor_ids[te_d_idx])
        if not train_donors.isdisjoint(test_donors):
            raise AssertionError("Donor leakage detected between train and test splits.")

        train_mask = np.isin(obs_donors, list(train_donors))
        test_mask = np.isin(obs_donors, list(test_donors))
        train_idx = np.flatnonzero(train_mask)
        test_idx = np.flatnonzero(test_mask)

        splits.append(
            FoldSplit(
                fold=fold_idx,
                train_idx=train_idx,
                test_idx=test_idx,
                train_donors=train_donors,
                test_donors=test_donors,
            )
        )
    return splits


def build_naive_nucleus_cv_splits(
    adata: ad.AnnData,
    n_splits: int = 5,
    seed: int = 42,
) -> list[FoldSplit]:
    """Build naive nucleus-level StratifiedKFold splits solely for Δ_leak ablation."""
    if n_splits < 2:
        raise ValueError(f"n_splits must be >= 2; got {n_splits}.")
    if "donor_id" not in adata.obs.columns or "condition" not in adata.obs.columns:
        raise ValueError("adata.obs must contain 'donor_id' and 'condition'.")

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    y = adata.obs["condition"].astype(str).to_numpy()
    obs_donors = adata.obs["donor_id"].astype(str).to_numpy()

    splits: list[FoldSplit] = []
    for fold_idx, (train_idx, test_idx) in enumerate(skf.split(np.arange(adata.n_obs), y)):
        splits.append(
            FoldSplit(
                fold=fold_idx,
                train_idx=np.asarray(train_idx, dtype=np.int64),
                test_idx=np.asarray(test_idx, dtype=np.int64),
                train_donors=frozenset(str(d) for d in obs_donors[train_idx]),
                test_donors=frozenset(str(d) for d in obs_donors[test_idx]),
            )
        )
    return splits


def build_cross_substance_split(
    adata: ad.AnnData,
    train_substance: str,
    test_substance: str,
) -> FoldSplit:
    """Build a strict zero-donor-overlap cross-substance transfer split (e.g., AUD -> OUD)."""
    if "substance" not in adata.obs.columns:
        raise ValueError("adata.obs must contain 'substance' for cross-substance splits.")
    validate_donor_uniqueness(adata)

    substances = adata.obs["substance"].astype(str).to_numpy()
    obs_donors = adata.obs["donor_id"].astype(str).to_numpy()

    train_idx = np.flatnonzero(substances == train_substance)
    test_idx = np.flatnonzero(substances == test_substance)
    if train_idx.size == 0 or test_idx.size == 0:
        raise ValueError(
            f"Cross-substance split '{train_substance}' -> '{test_substance}' has empty partition "
            f"(train={train_idx.size}, test={test_idx.size})."
        )

    train_donors = frozenset(str(d) for d in obs_donors[train_idx])
    test_donors = frozenset(str(d) for d in obs_donors[test_idx])
    if not train_donors.isdisjoint(test_donors):
        overlap = sorted(train_donors.intersection(test_donors))
        raise ValueError(f"Cross-substance donor leakage detected: {overlap}")

    return FoldSplit(
        fold=0,
        train_idx=train_idx,
        test_idx=test_idx,
        train_donors=train_donors,
        test_donors=test_donors,
    )


def generate_donor_label_permutations(
    donor_labels: dict[str, int],
    n_permutations: int = 200,
    seed: int = 42,
) -> list[dict[str, int]]:
    """Generate donor-level label permutations preserving exact class counts."""
    if n_permutations < 1:
        raise ValueError(f"n_permutations must be >= 1; got {n_permutations}.")
    if len(donor_labels) < 2:
        raise ValueError("donor_labels must contain at least 2 donors.")

    sorted_donors = sorted(donor_labels.keys())
    base_labels = np.array([int(donor_labels[d]) for d in sorted_donors], dtype=np.int64)
    rng = np.random.default_rng(seed)

    perms: list[dict[str, int]] = []
    for _ in range(n_permutations):
        shuffled = rng.permutation(base_labels)
        perms.append(
            {donor: int(label) for donor, label in zip(sorted_donors, shuffled, strict=True)}
        )
    return perms


def exact_permutation_pvalue(n_extreme: int, n_permutations: int) -> float:
    """Phipson & Smyth (2010, PMID:21044043) exact Monte Carlo p-value: (b + 1) / (B + 1)."""
    if n_permutations < 1:
        raise ValueError(f"n_permutations must be >= 1; got {n_permutations}.")
    if n_extreme < 0 or n_extreme > n_permutations:
        raise ValueError(
            f"n_extreme must satisfy 0 <= n_extreme <= n_permutations; "
            f"got n_extreme={n_extreme}, n_permutations={n_permutations}."
        )
    return float((n_extreme + 1) / (n_permutations + 1))


def summarize_split_balance(adata: ad.AnnData, splits: list[FoldSplit]) -> pd.DataFrame:
    """Return a per-fold audit DataFrame of donor counts, nucleus counts, and overlap."""
    rows: list[dict[str, object]] = []
    for s in splits:
        overlap = s.train_donors.intersection(s.test_donors)
        rows.append(
            {
                "fold": s.fold,
                "n_train_donors": len(s.train_donors),
                "n_test_donors": len(s.test_donors),
                "n_overlap_donors": len(overlap),
                "n_train_nuclei": int(s.train_idx.size),
                "n_test_nuclei": int(s.test_idx.size),
            }
        )
    return pd.DataFrame(rows)
