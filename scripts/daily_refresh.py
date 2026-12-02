"""Idempotent daily market OHLCV refresh, feature rebuild, and drift check."""
from __future__ import annotations

import sys
from pathlib import Path

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import MARKETS, MODELS_DIR
from src.data_loader import download_market_data
from src.drift import detect_return_drift
from src.features import compute_features, save_processed_dataset


def main() -> int:
    print("=== QUANTRISK DAILY MARKET REFRESH ===")
    failures = 0

    for market_name, cfg in MARKETS.items():
        try:
            raw_df = download_market_data(
                cfg,
                save=True,
                allow_cache_fallback=True,
                retries=3,
            )
            processed_df = compute_features(raw_df)
            save_processed_dataset(processed_df, market_name)

            drift_summary = "unavailable"
            model_path = MODELS_DIR / f"{market_name}_avp_lam0.50.joblib"
            if model_path.exists():
                bundle = joblib.load(model_path)
                ref_returns = bundle.get("reference_returns")
                if ref_returns is not None and "Log_Return_1d" in processed_df.columns:
                    drift = detect_return_drift(
                        np.asarray(ref_returns, dtype=np.float64),
                        processed_df["Log_Return_1d"].to_numpy(dtype=np.float64),
                    )
                    drift_summary = (
                        f"{drift['status']} "
                        f"(ks_p={drift['ks_p_value']:.4f}, "
                        f"norm_w={drift['normalized_drift_score']:.3f})"
                    )

            as_of = str(processed_df.index.max().date())
            print(
                f"  [OK] {market_name:9s} ({cfg.ticker:8s}) | "
                f"raw={len(raw_df)} proc={len(processed_df)} | "
                f"as_of={as_of} | drift={drift_summary}"
            )
        except Exception as exc:
            failures += 1
            print(f"  [ERR] {market_name:9s} ({cfg.ticker:8s}) | {exc}")

    print(f"=== COMPLETE (failures={failures}) ===")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
