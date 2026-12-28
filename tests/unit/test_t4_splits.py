"""Unit tests for Ticket T4: donor CV, small-cohort adaptation, transfer, and permutations."""

from __future__ import annotations

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from sud_fm_bench.splits import (
    build_cross_substance_split,
    build_donor_cv_splits,
    build_naive_nucleus_cv_splits,
    exact_permutation_pvalue,
    generate_donor_label_permutations,
    summarize_split_balance,
    validate_donor_uniqueness,
)


def test_validate_donor_uniqueness_rejects_conflicting_condition(
    synthetic_dlpfc_bundle: tuple[ad.AnnData, pd.DataFrame],
) -> None:
    adata, _ = synthetic_dlpfc_bundle
    corrupted = adata.copy()
    corrupted.obs["condition"] = corrupted.obs["condition"].astype(str)
    first_donor = str(corrupted.obs["donor_id"].iloc[0])
    donor_rows = np.flatnonzero(corrupted.obs["donor_id"].astype(str).to_numpy() == first_donor)
    corrupted.obs.iloc[donor_rows[0], corrupted.obs.columns.get_loc("condition")] = "control"
    corrupted.obs.iloc[donor_rows[1], corrupted.obs.columns.get_loc("condition")] = "case"

    with pytest.raises(ValueError, match=first_donor):
        validate_donor_uniqueness(corrupted)


def test_small_cohort_adapts_folds_and_covers_every_donor_once(
    synthetic_dlpfc_bundle: tuple[ad.AnnData, pd.DataFrame],
) -> None:
    adata, _ = synthetic_dlpfc_bundle
    # 12 donors < threshold=15 -> adapts n_splits=5 down to small_cohort_folds=4
    splits_a = build_donor_cv_splits(
        adata, n_splits=5, small_cohort_threshold=15, small_cohort_folds=4, seed=42
    )
    splits_b = build_donor_cv_splits(
        adata, n_splits=5, small_cohort_threshold=15, small_cohort_folds=4, seed=42
    )
    assert len(splits_a) == 4
    summary = summarize_split_balance(adata, splits_a)
    assert (summary["n_overlap_donors"] == 0).all()

    tested_donors: list[str] = []
    for fa, fb in zip(splits_a, splits_b, strict=True):
        assert fa.test_donors == fb.test_donors
        np.testing.assert_array_equal(fa.test_idx, fb.test_idx)
        tested_donors.extend(sorted(fa.test_donors))
    assert len(tested_donors) == adata.obs["donor_id"].nunique()
    assert len(set(tested_donors)) == adata.obs["donor_id"].nunique()


def test_naive_nucleus_cv_has_donor_overlap_for_delta_leak_ablation(
    synthetic_dlpfc_bundle: tuple[ad.AnnData, pd.DataFrame],
) -> None:
    adata, _ = synthetic_dlpfc_bundle
    naive_splits = build_naive_nucleus_cv_splits(adata, n_splits=4, seed=42)
    assert len(naive_splits) == 4
    summary = summarize_split_balance(adata, naive_splits)
    assert (summary["n_overlap_donors"] > 0).all()


def test_cross_substance_transfer_split_is_strictly_disjoint(
    synthetic_dlpfc_bundle: tuple[ad.AnnData, pd.DataFrame],
) -> None:
    adata, _ = synthetic_dlpfc_bundle
    split = build_cross_substance_split(adata, train_substance="AUD", test_substance="OUD")
    assert split.train_donors.isdisjoint(split.test_donors)
    assert len(split.train_donors) == 6
    assert len(split.test_donors) == 6
    assert set(adata.obs.iloc[split.train_idx]["substance"].unique()) == {"AUD"}
    assert set(adata.obs.iloc[split.test_idx]["substance"].unique()) == {"OUD"}


def test_donor_label_permutations_preserve_class_counts_and_seed_determinism() -> None:
    base = {f"D{i:02d}": int(i % 2) for i in range(12)}
    perms_a = generate_donor_label_permutations(base, n_permutations=25, seed=7)
    perms_b = generate_donor_label_permutations(base, n_permutations=25, seed=7)
    assert perms_a == perms_b
    assert len(perms_a) == 25
    for perm in perms_a:
        assert set(perm.keys()) == set(base.keys())
        assert sum(perm.values()) == sum(base.values())


def test_exact_permutation_pvalue_rejects_invalid_bounds() -> None:
    with pytest.raises(ValueError, match="n_permutations"):
        exact_permutation_pvalue(0, 0)
    with pytest.raises(ValueError, match="n_extreme"):
        exact_permutation_pvalue(-1, 100)
    with pytest.raises(ValueError, match="n_extreme"):
        exact_permutation_pvalue(101, 100)
