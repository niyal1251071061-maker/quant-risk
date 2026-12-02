"""Unit tests for AVP-Loss: finite-difference gradient/Hessian check and numerical stability."""
from __future__ import annotations

import numpy as np
import pytest
import xgboost as xgb

from src.loss import (
    avp_loss_value,
    avp_objective,
    vn_linex_loss_value,
    vn_linex_objective,
)


@pytest.mark.parametrize("lam", [0.0, 0.5, 1.0, 2.5, 5.0])
def test_avp_finite_difference_gradient_and_hessian(lam: float) -> None:
    """Analytical grad and hess must match central finite differences within 1e-5."""
    rng = np.random.default_rng(42)
    n = 64
    X = rng.normal(size=(n, 4))
    y = rng.normal(loc=0.0, scale=0.015, size=n)
    # Stay strictly away from the y == preds kink
    delta = rng.choice([-1.0, 1.0], size=n) * rng.uniform(0.002, 0.02, size=n)
    preds = y + delta
    sigma = rng.uniform(0.08, 0.45, size=n)

    dtrain = xgb.DMatrix(X, label=y, weight=sigma)
    grad, hess = avp_objective(preds, dtrain, lam=lam)

    eps = 1e-5
    loss_plus = avp_loss_value(y, preds + eps, sigma, lam=lam)
    loss_mid = avp_loss_value(y, preds, sigma, lam=lam)
    loss_minus = avp_loss_value(y, preds - eps, sigma, lam=lam)

    fd_grad = (loss_plus - loss_minus) / (2.0 * eps)
    fd_hess = (loss_plus - 2.0 * loss_mid + loss_minus) / (eps ** 2)

    np.testing.assert_allclose(grad, fd_grad, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(hess, fd_hess, rtol=1e-5, atol=1e-5)


def test_avp_asymmetry_and_stability() -> None:
    """Overestimation penalty > underestimation penalty; zero/tiny sigma and NaN preds handled safely."""
    X = np.zeros((4, 2))
    y = np.array([0.0, 0.0, 0.0, 0.0])
    preds = np.array([0.01, -0.01, 0.01, np.nan])
    sigma = np.array([0.25, 0.25, 0.0, 1e-8])

    dtrain = xgb.DMatrix(X, label=y, weight=sigma)
    grad, hess = avp_objective(preds, dtrain, lam=2.0)

    assert np.all(np.isfinite(grad))
    assert np.all(np.isfinite(hess))
    assert np.all(hess > 0.0)
    # Overestimation (idx 0) has strictly larger Hessian than underestimation (idx 1)
    assert hess[0] > hess[1]
    assert np.isclose(hess[1], 2.0)
    assert np.isclose(hess[0], 2.0 * (1.0 + 2.0 * 0.25))


@pytest.mark.parametrize("lam", [0.0, 0.25, 0.5, 1.0, 2.5])
def test_vn_linex_finite_difference_gradient_and_hessian(lam: float) -> None:
    """VN-LinEx analytical gradient and Hessian match central finite differences inside [-8, 8]."""
    rng = np.random.default_rng(99)
    n = 64
    X = rng.normal(size=(n, 4))
    y = rng.normal(loc=0.0, scale=0.01, size=n)
    sigma_ann = rng.uniform(0.14, 0.45, size=n)
    z_sigma = rng.uniform(0.0, 2.0, size=n)
    sigma_daily = np.maximum(sigma_ann / np.sqrt(252.0), 1e-4)
    c_t = np.maximum(lam * (1.0 + z_sigma), 1e-4)
    # Keep z strictly inside (-7.5, 7.5) for second-derivative interior check
    max_delta = np.minimum(0.015, 7.5 * sigma_daily / c_t)
    preds = y + rng.uniform(-1.0, 1.0, size=n) * max_delta

    dtrain = xgb.DMatrix(X, label=y, weight=sigma_ann)
    grad, hess = vn_linex_objective(preds, dtrain, lam=lam, z_sigma=z_sigma)

    eps = 1e-5
    loss_plus = vn_linex_loss_value(y, preds + eps, sigma_ann, lam=lam, z_sigma=z_sigma)
    loss_mid = vn_linex_loss_value(y, preds, sigma_ann, lam=lam, z_sigma=z_sigma)
    loss_minus = vn_linex_loss_value(y, preds - eps, sigma_ann, lam=lam, z_sigma=z_sigma)

    fd_grad = (loss_plus - loss_minus) / (2.0 * eps)
    fd_hess = (loss_plus - 2.0 * loss_mid + loss_minus) / (eps ** 2)

    np.testing.assert_allclose(grad, fd_grad, rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(hess, fd_hess, rtol=1e-4, atol=1e-4)
    assert np.all(hess > 0.0)


def test_vn_linex_clipping_and_convexity() -> None:
    """Beyond [-8, 8], VN-LinEx gradient matches linear continuation and hess stays strictly > 0."""
    X = np.zeros((4, 2))
    y = np.array([0.0, 0.0, 0.0, 0.0])
    preds = np.array([0.5, -0.5, 0.01, 0.02])  # extreme outliers trigger z clipping
    sigma_ann = np.array([0.16, 0.16, 0.0, 1e-8])
    z_sigma = np.array([2.0, 2.0, 0.0, 0.0])

    dtrain = xgb.DMatrix(X, label=y, weight=sigma_ann)
    grad, hess = vn_linex_objective(preds, dtrain, lam=2.5, z_sigma=z_sigma)

    assert np.all(np.isfinite(grad))
    assert np.all(np.isfinite(hess))
    assert np.all(hess > 0.0)
    # Check finite-difference gradient matches exact clamped slope even in linear continuation tail
    eps = 1e-5
    lp = vn_linex_loss_value(y[:2], preds[:2] + eps, sigma_ann[:2], lam=2.5, z_sigma=z_sigma[:2])
    lm = vn_linex_loss_value(y[:2], preds[:2] - eps, sigma_ann[:2], lam=2.5, z_sigma=z_sigma[:2])
    np.testing.assert_allclose(grad[:2], (lp - lm) / (2.0 * eps), rtol=1e-5, atol=1e-6)


def test_vn_linex_rejects_non_finite_preds() -> None:
    """NaN or Inf predictions must raise ValueError instead of masking corrupt states."""
    X = np.zeros((2, 2))
    dtrain = xgb.DMatrix(X, label=np.array([0.0, 0.0]), weight=np.array([0.16, 0.16]))
    with pytest.raises(ValueError, match="non-finite"):
        vn_linex_objective(np.array([0.0, np.nan]), dtrain, lam=0.5)
    with pytest.raises(ValueError, match="non-finite"):
        vn_linex_objective(np.array([0.0, np.inf]), dtrain, lam=0.5)
