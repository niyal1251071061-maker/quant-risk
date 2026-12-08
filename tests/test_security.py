"""Security hardening tests: validation, 413 payload limit, auth, headers, rate limit, sanitization."""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from src.api.cache import CacheAndRateLimiter
from src.api.main import app, state
from src.api.security import sanitize_filename


@pytest.fixture(scope="module")
def client() -> TestClient:
    with TestClient(app) as c:
        yield c


def test_invalid_ticker_and_sqli_rejected_422(client: TestClient) -> None:
    r1 = client.get("/predict", params={"ticker": "INVALID", "lam": 0.5})
    assert r1.status_code == 422

    r2 = client.get("/predict", params={"ticker": "^NSEI' OR 1=1--", "lam": 0.5})
    assert r2.status_code == 422


def test_out_of_range_lambda_rejected_422(client: TestClient) -> None:
    r_neg = client.get("/predict", params={"ticker": "^NSEI", "lam": -0.1})
    assert r_neg.status_code == 422

    r_high = client.get("/predict", params={"ticker": "^NSEI", "lam": 9.9})
    assert r_high.status_code == 422


def test_oversized_payload_rejected_413(client: TestClient) -> None:
    big_body = b"x" * (1_048_576 + 100)
    resp = client.post("/pipeline/refresh", content=big_body)
    assert resp.status_code == 413


def test_admin_routes_require_valid_api_key(client: TestClient) -> None:
    r_missing = client.post("/pipeline/refresh")
    assert r_missing.status_code == 401
    assert r_missing.headers.get("Cache-Control") == "no-store"

    r_wrong = client.post("/pipeline/refresh", headers={"X-API-Key": "wrong-key"})
    assert r_wrong.status_code == 403


def test_security_response_headers_present(client: TestClient) -> None:
    resp = client.get("/health")
    assert resp.headers.get("X-Content-Type-Options") == "nosniff"
    assert resp.headers.get("X-Frame-Options") == "DENY"
    assert resp.headers.get("Referrer-Policy") == "strict-origin-when-cross-origin"
    assert resp.headers.get("Content-Security-Policy") == "default-src 'none'; frame-ancestors 'none'"

    https_resp = client.get("/health", headers={"X-Forwarded-Proto": "https"})
    assert https_resp.headers.get("Strict-Transport-Security") == "max-age=31536000; includeSubDomains"


def test_filename_path_traversal_sanitization() -> None:
    assert sanitize_filename("../../etc/passwd") == "passwd"
    assert sanitize_filename("..\\..\\secret\\report 2026.csv") == "report_2026.csv"
    with pytest.raises(ValueError):
        sanitize_filename("../../..")


def test_redis_fallback_and_rate_limit_trigger(client: TestClient) -> None:
    fallback_cache = CacheAndRateLimiter(redis_url="redis://127.0.0.1:59999/0", rate_limit_per_min=3)
    assert fallback_cache.backend_name == "in-memory-fallback"
    assert fallback_cache.check_rate_limit("10.0.0.1") is True
    assert fallback_cache.check_rate_limit("10.0.0.1") is True
    assert fallback_cache.check_rate_limit("10.0.0.1") is True
    assert fallback_cache.check_rate_limit("10.0.0.1") is False

    # Trigger 429 on live app state temporarily
    orig_limit = state.cache.rate_limit_per_min
    state.cache.rate_limit_per_min = 2
    state.cache._mem_rate.clear()
    try:
        assert client.get("/predict", params={"ticker": "^NSEI", "lam": 0.5}).status_code == 200
        assert client.get("/predict", params={"ticker": "^NSEI", "lam": 0.5}).status_code == 200
        r_429 = client.get("/predict", params={"ticker": "^NSEI", "lam": 0.5})
        assert r_429.status_code == 429
    finally:
        state.cache.rate_limit_per_min = orig_limit
        state.cache._mem_rate.clear()
