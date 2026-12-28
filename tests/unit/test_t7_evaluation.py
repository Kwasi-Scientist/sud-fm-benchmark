"""Unit tests for Ticket T7: trimmed-mean pooling, temperature/Platt calibration, and donor CIs."""

from __future__ import annotations

from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from sud_fm_bench.config import load_study_config
from sud_fm_bench.evaluation.calibration import (
    apply_temperature_scaling,
    compute_calibration_metrics,
    fit_platt_scaler,
    fit_temperature_scaler,
)
from sud_fm_bench.evaluation.classification import evaluate_representation_donor_cv
from sud_fm_bench.evaluation.pooling import pool_embeddings_by_donor_cell_class

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_trimmed_mean_pooling_is_row_order_invariant_and_enforces_floor(
    synthetic_dlpfc_bundle: tuple[ad.AnnData, pd.DataFrame],
) -> None:
    adata, _ = synthetic_dlpfc_bundle
    rng = np.random.default_rng(13)
    emb = rng.normal(size=(adata.n_obs, 8)).astype(np.float32)
    perm = rng.permutation(adata.n_obs)

    pa, ma = pool_embeddings_by_donor_cell_class(emb, adata.obs, rule="trimmed_mean_10pct")
    pb, mb = pool_embeddings_by_donor_cell_class(
        emb[perm], adata.obs.iloc[perm], rule="trimmed_mean_10pct"
    )
    assert ma.equals(mb)
    np.testing.assert_allclose(pa, pb, rtol=1e-5, atol=1e-6)

    # High min_nuclei floor drops all strata cleanly
    empty_p, empty_m = pool_embeddings_by_donor_cell_class(emb, adata.obs, min_nuclei=500)
    assert empty_p.shape == (0, 8)
    assert len(empty_m) == 0


def test_temperature_scaling_reduces_nll_on_overconfident_logits() -> None:
    # Overconfident logits with 20% label noise -> optimal temperature T > 1.0
    logits = np.array([-8.0, -7.0, -6.0, -5.0, -4.0, 4.0, 5.0, 6.0, 7.0, 8.0])
    y_true = np.array([0, 0, 0, 0, 1, 0, 1, 1, 1, 1], dtype=np.int64)

    temp = fit_temperature_scaler(logits, y_true)
    assert temp > 1.0

    raw_prob = apply_temperature_scaling(logits, 1.0)
    cal_prob = apply_temperature_scaling(logits, temp)
    raw_cal = compute_calibration_metrics(y_true, raw_prob, n_bins=5, strategy="quantile")
    scaled_cal = compute_calibration_metrics(y_true, cal_prob, n_bins=5, strategy="quantile")
    assert scaled_cal.nll < raw_cal.nll

    slope, intercept = fit_platt_scaler(logits, y_true)
    assert np.isfinite(slope) and np.isfinite(intercept)


def test_donor_cv_returns_valid_bootstrap_ci_and_rejects_bad_mode(
    synthetic_positive_glial_adata: ad.AnnData,
) -> None:
    smoke_cfg = load_study_config(REPO_ROOT / "configs" / "smoke_synthetic.yaml")
    x_dense = synthetic_positive_glial_adata.X.toarray().astype(np.float32)

    score = evaluate_representation_donor_cv(
        x_dense,
        synthetic_positive_glial_adata,
        smoke_cfg.evaluation,
        cell_class="Astrocyte",
        mode="donor_cv",
    )
    assert 0.0 <= score.ci_low_auroc <= score.ci_high_auroc <= 1.0
    assert 0.0 <= score.brier <= 1.0
    assert 0.0 <= score.ece_q5 <= 1.0
    assert score.nll >= 0.0

    with pytest.raises(ValueError, match="mode"):
        evaluate_representation_donor_cv(
            x_dense,
            synthetic_positive_glial_adata,
            smoke_cfg.evaluation,
            cell_class="Astrocyte",
            mode="invalid_mode",
        )
