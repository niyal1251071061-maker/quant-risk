"""Return distribution drift detection using Kolmogorov-Smirnov and Wasserstein distance."""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy import stats


def detect_return_drift(
    reference_returns: np.ndarray,
    recent_returns: np.ndarray,
    window: int = 60,
) -> dict[str, Any]:
    """Compare trailing `window` days of Log_Return_1d against reference training returns.

    Returns status in {'normal', 'watch', 'retrain_recommended'} along with K-S p-value
    and normalized Wasserstein distance.
    """
    ref = np.asarray(reference_returns, dtype=np.float64)
    rec = np.asarray(recent_returns[-window:], dtype=np.float64)
    ref = ref[np.isfinite(ref)]
    rec = rec[np.isfinite(rec)]

    if len(ref) < 30 or len(rec) < 20:
        return {
            "status": "normal",
            "ks_stat": 0.0,
            "ks_p_value": 1.0,
            "wasserstein_distance": 0.0,
            "normalized_drift_score": 0.0,
            "window_days": len(rec),
        }

    ks_res = stats.ks_2samp(ref, rec)
    w_dist = float(stats.wasserstein_distance(ref, rec))
    ref_std = float(np.std(ref, ddof=1))
    norm_score = w_dist / ref_std if ref_std > 1e-12 else 0.0
    p_val = float(ks_res.pvalue)

    if p_val < 0.01 or norm_score > 0.50:
        status = "retrain_recommended"
    elif p_val < 0.05 or norm_score > 0.30:
        status = "watch"
    else:
        status = "normal"

    return {
        "status": status,
        "ks_stat": float(ks_res.statistic),
        "ks_p_value": p_val,
        "wasserstein_distance": w_dist,
        "normalized_drift_score": float(norm_score),
        "window_days": len(rec),
    }
