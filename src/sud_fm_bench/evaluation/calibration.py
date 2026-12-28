"""Small-sample probability calibration (Temperature/Platt) & M=5 quantile ECE (Ticket T7)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression

_EPS = 1e-12


@dataclass(frozen=True)
class CalibrationMetrics:
    brier: float
    nll: float
    ece_quantile: float
    calibration_slope: float
    calibration_intercept: float


def fit_temperature_scaler(logits: np.ndarray, y_true: np.ndarray) -> float:
    """Fit positive temperature scalar T > 0 minimizing NLL on inner-CV logits."""
    z = np.asarray(logits, dtype=np.float64).ravel()
    y = np.asarray(y_true, dtype=np.float64).ravel()
    if z.size == 0 or z.size != y.size:
        raise ValueError("logits and y_true must be non-empty 1D arrays of equal length.")
    if np.unique(y).size < 2 or float(np.std(z)) < 1e-10:
        return 1.0

    def _nll(log_t: float) -> float:
        temp = float(np.exp(log_t))
        scaled = z / temp
        # Numerically stable binary cross-entropy from logits
        return float(np.mean(np.logaddexp(0.0, scaled) - y * scaled))

    res = minimize_scalar(_nll, bounds=(np.log(0.05), np.log(20.0)), method="bounded")
    return float(np.exp(res.x))


def apply_temperature_scaling(logits: np.ndarray, temperature: float) -> np.ndarray:
    """Convert raw logits to temperature-calibrated probabilities."""
    if temperature <= 0.0:
        raise ValueError(f"temperature must be strictly positive; got {temperature}.")
    z = np.asarray(logits, dtype=np.float64)
    return np.asarray(expit(z / float(temperature)), dtype=np.float64)


def fit_platt_scaler(logits: np.ndarray, y_true: np.ndarray) -> tuple[float, float]:
    """Fit 2-DOF Platt logistic recalibration (slope, intercept) on inner-CV logits."""
    z = np.asarray(logits, dtype=np.float64).reshape(-1, 1)
    y = np.asarray(y_true, dtype=np.int64).ravel()
    if np.unique(y).size < 2 or float(np.std(z)) < 1e-10:
        return 1.0, 0.0
    lr = LogisticRegression(C=1e4, solver="lbfgs", max_iter=1000)
    lr.fit(z, y)
    return float(lr.coef_[0, 0]), float(lr.intercept_[0])


def compute_calibration_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    n_bins: int = 5,
    strategy: str = "quantile",
) -> CalibrationMetrics:
    """Compute Brier, NLL, equal-frequency quantile ECE (M=5), and logistic slope/intercept."""
    y = np.asarray(y_true, dtype=np.float64).ravel()
    p_raw = np.asarray(y_prob, dtype=np.float64).ravel()
    if y.size == 0 or y.size != p_raw.size:
        raise ValueError("y_true and y_prob must be non-empty 1D arrays of equal length.")
    if n_bins < 1:
        raise ValueError(f"n_bins must be >= 1; got {n_bins}.")
    if strategy not in {"quantile", "uniform"}:
        raise ValueError(f"strategy must be 'quantile' or 'uniform'; got '{strategy}'.")

    p_clip = np.clip(p_raw, _EPS, 1.0 - _EPS)
    brier = float(np.mean((p_raw - y) ** 2))
    nll = float(-np.mean(y * np.log(p_clip) + (1.0 - y) * np.log(1.0 - p_clip)))

    n = y.size
    if strategy == "quantile":
        order = np.argsort(p_raw, kind="mergesort")
        n_eff = min(int(n_bins), n)
        bin_indices = np.array_split(order, n_eff)
        ece = 0.0
        for idx in bin_indices:
            if idx.size == 0:
                continue
            acc = float(np.mean(y[idx]))
            conf = float(np.mean(p_raw[idx]))
            ece += (idx.size / n) * abs(acc - conf)
    else:
        edges = np.linspace(0.0, 1.0, int(n_bins) + 1)
        ece = 0.0
        for b in range(int(n_bins)):
            lo, hi = edges[b], edges[b + 1]
            mask = (p_raw >= lo) & (p_raw <= hi if b == int(n_bins) - 1 else p_raw < hi)
            if not np.any(mask):
                continue
            acc = float(np.mean(y[mask]))
            conf = float(np.mean(p_raw[mask]))
            ece += (float(np.sum(mask)) / n) * abs(acc - conf)

    # Logistic recalibration slope & intercept (Van Calster et al., PMID:31842878)
    z = logit(p_clip)
    slope, intercept = fit_platt_scaler(z, y.astype(np.int64))

    return CalibrationMetrics(
        brier=brier,
        nll=nll,
        ece_quantile=float(ece),
        calibration_slope=slope,
        calibration_intercept=intercept,
    )
