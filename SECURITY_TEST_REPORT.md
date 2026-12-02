# Security, Leakage & Mathematical Verification Report

**Suite:** `pytest -v` (`tests/test_loss.py`, `tests/test_leakage.py`, `tests/test_api.py`, `tests/test_security.py`)  
**Linter:** `ruff check src tests app.py` — **0 errors (All checks passed)**  
**Test Result:** **30 passed in 17.74s**

| Category | Test Case | Expected Behavior | Status |
|---|---|---|---|
| **Math / Loss (AVP)** | `test_avp_finite_difference_gradient_and_hessian[0.0..5.0]` (5 cases) | Analytical `grad` & `hess` match central finite differences within `1e-5` | **PASSED** |
| **Math / Loss (AVP)** | `test_avp_asymmetry_and_stability` | Overestimation `hess >` underestimation `hess`; NaN/tiny inputs guarded | **PASSED** |
| **Math / Loss (VN-LinEx)** | `test_vn_linex_finite_difference_gradient_and_hessian[0.0..2.5]` (5 cases) | Analytical `grad` & `hess` match central finite differences inside `[-8, 8]` | **PASSED** |
| **Math / Loss (VN-LinEx)** | `test_vn_linex_clipping_and_convexity` | Smooth linear continuation beyond `[-8, 8]`, finite `grad`/`hess`, `hess > 0` | **PASSED** |
| **Leakage** | `test_strict_future_perturbation_zero_leakage` | Perturbing last 10 raw price rows leaves all earlier features (`FEATURE_COLUMNS`, `SMA_200`, `Vol_ZScore_252d`) bit-for-bit identical | **PASSED** |
| **Leakage** | `test_walkforward_chronological_ordering_and_purge_gap` | `max(train_dates) < min(test_dates)` and `purge_gap >= 1` on every fold | **PASSED** |
| **Leakage** | `test_hysteresis_overlay_zero_future_leakage` | Perturbing future predictions leaves earlier hysteresis positions bit-for-bit identical | **PASSED** |
| **Leakage** | `test_continuous_vol_overlay_zero_future_leakage` | Perturbing future predictions/volatility/prices leaves earlier continuous weights bit-for-bit identical | **PASSED** |
| **API / Health** | `test_health_endpoint` | Returns DB backend, cache backend, loaded `.joblib` models (`25`), uptime (`200`) | **PASSED** |
| **API / Markets** | `test_markets_endpoint` | Returns allowlisted 5-market metadata (`^NSEI`, `^NSEBANK`, `^GSPC`, `QQQ`, `GLD`) (`200`) | **PASSED** |
| **API / Perf** | `test_predict_cold_miss_and_warm_hit_latency` | Cold `MISS` (`< 2000 ms`) vs. Warm `HIT` (`< 50 ms`) with SHAP `human_label` (`200`) | **PASSED** |
| **API / Sim** | `test_simulate_endpoint_valid_and_invalid` | Valid `QQQ` crash sim (`200`), out-of-range capital & unknown preset rejected (`422`) | **PASSED** |
| **API / Bench** | `test_benchmarks_endpoint` | Returns strategy matrix, crisis regimes, λ ablation, equity curves (`200`) | **PASSED** |
| **API / Contract** | `test_full_five_market_frontend_contract` | Verifies `/predict`, `/metrics/benchmarks` (dynamic `lam`), `/simulate` (all 3 presets), and `/scenarios` across all 5 markets (`200`) | **PASSED** |
| **API / Jobs** | `test_cleanup_expired_jobs_endpoint` | Rejects unauthenticated (`401`); cleans expired cache/exports with valid `X-API-Key` (`200`) | **PASSED** |
| **Input Validation** | `test_invalid_ticker_and_sqli_rejected_422` | Rejects non-allowlisted tickers & SQLi strings (`422`) | **PASSED** |
| **Input Validation** | `test_out_of_range_lambda_rejected_422` | Rejects `lam < 0.0` or `lam > 5.0` (`422`) | **PASSED** |
| **DoS / Payload** | `test_oversized_payload_rejected_413` | Pure ASGI `PayloadSizeLimitMiddleware` rejects bodies `> 1 MB` (`413`) | **PASSED** |
| **AuthN / AuthZ** | `test_admin_routes_require_valid_api_key` | Missing `X-API-Key` → `401` + `Cache-Control: no-store`; wrong key → `403` | **PASSED** |
| **HTTP Hardening** | `test_security_response_headers_present` | Injects `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy` | **PASSED** |
| **Path Traversal** | `test_filename_path_traversal_sanitization` | Strips `../`, `..\\`, and non-alphanumeric chars; rejects empty filenames | **PASSED** |
| **Rate Limit / Cache** | `test_redis_fallback_and_rate_limit_trigger` | Seamless in-memory TTL fallback when Redis offline; sliding-window triggers `429` | **PASSED** |
