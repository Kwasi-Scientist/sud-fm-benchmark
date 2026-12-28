"""Nested donor-CV classification, Δ_leak inflation, transfer, and bootstrap CIs (Ticket T7)."""

from __future__ import annotations

from dataclasses import dataclass

import anndata as ad
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from sud_fm_bench.config import EvaluationConfig
from sud_fm_bench.evaluation.calibration import (
    apply_temperature_scaling,
    compute_calibration_metrics,
    fit_temperature_scaler,
)
from sud_fm_bench.evaluation.pooling import pool_embeddings_by_donor_cell_class
from sud_fm_bench.splits import build_naive_nucleus_cv_splits


@dataclass(frozen=True)
class BenchmarkScore:
    auroc: float
    auprc: float
    brier: float
    nll: float
    ece_q5: float
    ci_low_auroc: float
    ci_high_auroc: float


def _stratified_bootstrap_auroc_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    n_bootstrap: int,
    seed: int,
) -> tuple[float, float]:
    """Compute stratified bootstrap 95% percentile CI for AUROC."""
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(y_prob, dtype=np.float64)
    pos_idx = np.flatnonzero(y == 1)
    neg_idx = np.flatnonzero(y == 0)
    if pos_idx.size == 0 or neg_idx.size == 0:
        return float("nan"), float("nan")

    rng = np.random.default_rng(seed)
    scores: list[float] = []
    for _ in range(max(int(n_bootstrap), 1)):
        b_pos = rng.choice(pos_idx, size=pos_idx.size, replace=True)
        b_neg = rng.choice(neg_idx, size=neg_idx.size, replace=True)
        idx = np.concatenate([b_pos, b_neg])
        scores.append(float(roc_auc_score(y[idx], p[idx])))

    lo, hi = np.percentile(scores, [2.5, 97.5])
    return float(lo), float(hi)


def _fit_nested_l2_with_temperature(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    *,
    c_grid: list[float],
    inner_cv_folds: int,
    seed: int,
) -> np.ndarray:
    """Select L2 C and fit temperature scaler strictly inside outer-train donors."""
    min_class = int(np.bincount(y_train).min())
    eff_inner = min(int(inner_cv_folds), min_class)

    best_c = float(c_grid[len(c_grid) // 2])
    best_temp = 1.0

    if eff_inner >= 2:
        inner_skf = StratifiedKFold(n_splits=eff_inner, shuffle=True, random_state=seed)
        best_nll = float("inf")
        best_oof_logits = np.zeros(len(y_train), dtype=np.float64)

        for c_val in c_grid:
            oof_logits = np.zeros(len(y_train), dtype=np.float64)
            for in_tr, in_va in inner_skf.split(x_train, y_train):
                pipe = Pipeline(
                    [
                        ("scaler", StandardScaler(with_mean=True, with_std=False)),
                        (
                            "clf",
                            LogisticRegression(
                                C=float(c_val),
                                class_weight="balanced",
                                solver="lbfgs",
                                max_iter=1000,
                                random_state=seed,
                            ),
                        ),
                    ]
                )
                pipe.fit(x_train[in_tr], y_train[in_tr])
                oof_logits[in_va] = pipe.decision_function(x_train[in_va])

            nll = float(np.mean(np.logaddexp(0.0, oof_logits) - y_train * oof_logits))
            if nll < best_nll:
                best_nll = nll
                best_c = float(c_val)
                best_oof_logits = oof_logits

        best_temp = fit_temperature_scaler(best_oof_logits, y_train)

    final_pipe = Pipeline(
        [
            ("scaler", StandardScaler(with_mean=True, with_std=False)),
            (
                "clf",
                LogisticRegression(
                    C=best_c,
                    class_weight="balanced",
                    solver="lbfgs",
                    max_iter=1000,
                    random_state=seed,
                ),
            ),
        ]
    )
    final_pipe.fit(x_train, y_train)
    test_logits = final_pipe.decision_function(x_test)
    return apply_temperature_scaling(test_logits, best_temp)


def evaluate_representation_donor_cv(
    embeddings: np.ndarray,
    adata: ad.AnnData,
    eval_cfg: EvaluationConfig,
    *,
    cell_class: str,
    mode: str = "donor_cv",
    seed: int = 42,
    min_nuclei: int = 10,
) -> BenchmarkScore:
    """Run nested L2 logistic + temperature calibration in donor_cv or naive_cv mode."""
    if mode not in {"donor_cv", "naive_cv"}:
        raise ValueError(f"mode must be 'donor_cv' or 'naive_cv'; got '{mode}'.")

    emb = np.asarray(embeddings, dtype=np.float64)
    if emb.shape[0] != adata.n_obs:
        raise ValueError(
            f"embeddings row count ({emb.shape[0]}) does not match adata.n_obs ({adata.n_obs})."
        )

    cc_mask = adata.obs["cell_class"].astype(str).to_numpy() == cell_class
    if not np.any(cc_mask):
        raise ValueError(f"No nuclei found for cell_class='{cell_class}'.")

    sub_adata = adata[cc_mask].copy()
    sub_emb = emb[cc_mask]

    if mode == "donor_cv":
        pooled_x, pooled_meta = pool_embeddings_by_donor_cell_class(
            sub_emb,
            sub_adata.obs,
            rule=eval_cfg.donor_pooling_primary,
            min_nuclei=min_nuclei,
        )
        y_eval = (pooled_meta["condition"].astype(str).to_numpy() == "case").astype(np.int64)
        n_donors = len(pooled_meta)
        eff_outer = (
            min(eval_cfg.outer_cv_folds, eval_cfg.outer_cv_small_cohort_folds)
            if n_donors < eval_cfg.outer_cv_small_cohort_threshold
            else eval_cfg.outer_cv_folds
        )
        min_class = int(np.bincount(y_eval).min())
        eff_outer = min(eff_outer, min_class)
        if eff_outer < 2:
            raise ValueError(
                f"Cannot run donor_cv for '{cell_class}'; smallest class has {min_class} donors."
            )

        skf = StratifiedKFold(n_splits=eff_outer, shuffle=True, random_state=seed)
        oof_prob = np.zeros(n_donors, dtype=np.float64)
        for fold_idx, (tr_idx, te_idx) in enumerate(skf.split(pooled_x, y_eval)):
            oof_prob[te_idx] = _fit_nested_l2_with_temperature(
                pooled_x[tr_idx],
                y_eval[tr_idx],
                pooled_x[te_idx],
                c_grid=eval_cfg.l2_c_grid,
                inner_cv_folds=eval_cfg.inner_cv_folds,
                seed=seed + fold_idx,
            )
    else:
        # Naive nucleus-level CV ablation (deliberately permits donor leakage to quantify Δ_leak)
        y_eval = (sub_adata.obs["condition"].astype(str).to_numpy() == "case").astype(np.int64)
        naive_splits = build_naive_nucleus_cv_splits(
            sub_adata,
            n_splits=eval_cfg.outer_cv_folds,
            seed=seed,
        )
        oof_prob = np.zeros(sub_adata.n_obs, dtype=np.float64)
        for fold in naive_splits:
            pipe = Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "clf",
                        LogisticRegression(
                            C=1.0,
                            solver="lbfgs",
                            max_iter=1000,
                            random_state=seed + fold.fold,
                        ),
                    ),
                ]
            )
            pipe.fit(sub_emb[fold.train_idx], y_eval[fold.train_idx])
            oof_prob[fold.test_idx] = pipe.predict_proba(sub_emb[fold.test_idx])[:, 1]

    auroc = float(roc_auc_score(y_eval, oof_prob))
    auprc = float(average_precision_score(y_eval, oof_prob))
    cal = compute_calibration_metrics(
        y_eval,
        oof_prob,
        n_bins=eval_cfg.ece_n_bins,
        strategy=eval_cfg.ece_binning_strategy,
    )
    ci_lo, ci_hi = _stratified_bootstrap_auroc_ci(
        y_eval,
        oof_prob,
        n_bootstrap=eval_cfg.n_bootstrap,
        seed=seed,
    )

    return BenchmarkScore(
        auroc=auroc,
        auprc=auprc,
        brier=cal.brier,
        nll=cal.nll,
        ece_q5=cal.ece_quantile,
        ci_low_auroc=ci_lo,
        ci_high_auroc=ci_hi,
    )
