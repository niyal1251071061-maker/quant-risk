"""API functional, schema, caching, simulator, and latency tests."""
from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.api.main import app, state
from src.config import ADMIN_API_KEY


@pytest.fixture(scope="module")
def client() -> TestClient:
    with TestClient(app) as c:
        yield c


def test_health_endpoint(client: TestClient) -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["db_backend"] in {"sqlite", "postgresql", "sqlite-fallback"}
    assert data["cache_backend"] in {"redis", "in-memory-fallback"}
    assert len(data["loaded_models"]) >= 10


def test_markets_endpoint(client: TestClient) -> None:
    resp = client.get("/markets")
    assert resp.status_code == 200
    data = resp.json()
    tickers = {m["ticker"] for m in data["markets"]}
    assert tickers == {"^NSEI", "^NSEBANK", "^GSPC", "QQQ", "GLD"}


def test_predict_cold_miss_and_warm_hit_latency(client: TestClient) -> None:
    state.cache.invalidate_prefix("predict:")
    r_cold = client.get("/predict", params={"ticker": "^NSEI", "lam": 0.5})
    assert r_cold.status_code == 200
    d_cold = r_cold.json()
    assert d_cold["cache_status"] == "MISS"
    assert d_cold["ticker"] == "^NSEI"
    assert d_cold["lam"] == 0.5
    assert 0 <= d_cold["danger_score"] <= 100
    assert d_cold["danger_label"] in {"Calm", "Caution", "High Danger"}
    assert d_cold["signal_short"] in {"Full Allocation", "Scaled Exposure", "Defensive", "Cash"}
    assert 0.0 <= d_cold["recommended_allocation_pct"] <= 100.0
    assert len(d_cold["plain_english_brief"]) > 20
    assert "human_label" in d_cold["top_shap_drivers"][0]
    assert d_cold["latency_ms"] < 2000.0

    r_warm = client.get("/predict", params={"ticker": "^NSEI", "lam": 0.5})
    assert r_warm.status_code == 200
    d_warm = r_warm.json()
    assert d_warm["cache_status"] == "HIT"
    assert d_warm["latency_ms"] < 50.0


def test_simulate_endpoint_valid_and_invalid(client: TestClient) -> None:
    state.cache.invalidate_prefix("simulate:")
    r_ok = client.get(
        "/simulate",
        params={"ticker": "QQQ", "lam": 0.5, "capital": 25000, "preset": "covid_2020"},
    )
    assert r_ok.status_code == 200
    sim = r_ok.json()
    assert sim["market"] == "QQQ"
    assert sim["capital"] == 25000.0
    assert sim["preset"] == "covid_2020"
    assert len(sim["strategies"]) == 5
    assert len(sim["dates"]) > 10
    assert "crash_money_saved" in sim

    r_bad_cap = client.get("/simulate", params={"ticker": "QQQ", "capital": 10})
    assert r_bad_cap.status_code == 422

    r_bad_preset = client.get("/simulate", params={"ticker": "QQQ", "preset": "unknown_crash"})
    assert r_bad_preset.status_code == 422


def test_benchmarks_endpoint(client: TestClient) -> None:
    state.cache.invalidate_prefix("benchmarks:")
    resp = client.get("/metrics/benchmarks", params={"ticker": "^GSPC"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["market"] == "SP500"
    assert isinstance(data["lam"], (int, float))
    assert len(data["full_oos"]) >= 6
    assert len(data["crisis_regimes"]) >= 12
    assert len(data["lambda_ablation"]) >= 5
    assert "dates" in data["equity_series"]

    cached_resp = client.get("/metrics/benchmarks", params={"ticker": "^GSPC"})
    assert cached_resp.status_code == 200
    assert isinstance(cached_resp.json()["lam"], (int, float))


def test_cleanup_expired_jobs_endpoint(client: TestClient) -> None:
    unauth = client.post("/api/v1/jobs/cleanup-expired")
    assert unauth.status_code == 401

    auth = client.post(
        "/api/v1/jobs/cleanup-expired",
        headers={"X-API-Key": ADMIN_API_KEY},
    )
    assert auth.status_code == 200
    body = auth.json()
    assert body["status"] == "cleaned"
    assert body["expired_cache_entries_removed"] >= 0
    assert body["expired_export_files_removed"] >= 0


def test_full_five_market_frontend_contract(client: TestClient) -> None:
    """Verify every market, preset, and chart array matches the Next.js frontend contract."""
    import math

    tickers = ["^NSEI", "^NSEBANK", "^GSPC", "QQQ", "GLD"]
    presets = ["full", "covid_2020", "rate_hikes_2022"]

    for ticker in tickers:
        pred_resp = client.get("/predict", params={"ticker": ticker, "lam": 0.5})
        assert pred_resp.status_code == 200
        pred = pred_resp.json()
        assert pred["drift"]["status"] in {"normal", "watch", "retrain_recommended"}
        assert isinstance(pred["drift"]["ks_p_value"], float)
        assert isinstance(pred["drift"]["wasserstein_distance"], float)
        assert pred["vix_close"] is None or math.isfinite(pred["vix_close"])
        assert pred["volatility_14d"] is None or math.isfinite(pred["volatility_14d"])
        assert len(pred["top_shap_drivers"]) == 5

        bench_resp = client.get("/metrics/benchmarks", params={"ticker": ticker, "lam": 1.0})
        assert bench_resp.status_code == 200
        bench = bench_resp.json()
        assert bench["lam"] == 1.0
        eq = bench["equity_series"]
        assert len(eq["dates"]) > 500
        for key in [
            "Buy & Hold",
            "Buy & Hold [Vol-Target]",
            "SMA-200 Filter",
            "XGBoost (MSE) [Vol-Overlay]",
            "XGBoost (MSE) [Cal]",
            "XGBoost (AVP) [Overlay]",
            "XGBoost (VN-LinEx) [Overlay]",
        ]:
            assert len(eq["equity"][key]) == len(eq["dates"])
            assert len(eq["drawdown_pct"][key]) == len(eq["dates"])
        assert len(bench["var_backtest"]) == 5
        overlay_abl = [r for r in bench["lambda_ablation"] if r["Mode"] == "Overlay"]
        assert len(overlay_abl) == 5
        assert all("Total_Return" in row for row in bench["crisis_regimes"])

        sc_resp = client.get("/scenarios", params={"ticker": ticker, "lam": 0.5})
        assert sc_resp.status_code == 200
        sc = sc_resp.json()
        assert len(sc["tail_metrics"]) == 4
        assert len(sc["named_regimes"]) == 3
        for tm in sc["tail_metrics"]:
            assert math.isfinite(tm["best_1y_pct"])
            assert math.isfinite(tm["worst_1y_pct"])
            assert math.isfinite(tm["cvar_95_pct"])
            assert tm["max_underwater_days"] >= 0

        for preset in presets:
            sim_resp = client.get(
                "/simulate",
                params={"ticker": ticker, "lam": 0.5, "preset": preset},
            )
            assert sim_resp.status_code == 200
            sim = sim_resp.json()
            assert len(sim["dates"]) > 10
            assert len(sim["strategies"]) == 5
            for s in sim["strategies"]:
                assert math.isfinite(s["final_value"])
                assert math.isfinite(s["total_profit"])
                assert math.isfinite(s["worst_crash_loss"])
            for series_vals in sim["series"].values():
                assert len(series_vals) == len(sim["dates"])
                assert all(math.isfinite(v) for v in series_vals)


def test_risk_baselines_endpoint(client: TestClient) -> None:
    """Verify /metrics/risk-baselines returns all 5 classical & Kupiec/Christoffersen rows."""
    state.cache._mem_rate.clear()
    for ticker in ["^NSEI", "^NSEBANK", "^GSPC", "QQQ", "GLD"]:
        resp = client.get("/metrics/risk-baselines", params={"ticker": ticker})
        assert resp.status_code == 200
        data = resp.json()
        assert len(data["rows"]) == 5
        models = {r["Model"] for r in data["rows"]}
        assert "GARCH(1,1) Causal VaR (95%)" in models
        assert "Historical VaR (252d, 95%)" in models
        assert "Parametric Normal VaR (252d, 95%)" in models
        assert "EWMA RiskMetrics (λ=0.94, 95%)" in models


def test_shap_additivity_and_no_1_tree_collapse(client: TestClient) -> None:
    """All 5 production models must have >= 10 trees and exact SHAP additivity (< 1e-4)."""
    import numpy as np
    import shap
    import xgboost as xgb

    from src.config import FEATURE_COLUMNS, MARKETS

    for market_name in MARKETS:
        bundle = state.models[(market_name, 0.5)]
        booster: xgb.Booster = bundle["booster"]
        best_it = int(bundle["best_iteration"])
        assert best_it >= 10, f"{market_name} collapsed to {best_it} trees"
        assert booster.num_boosted_rounds() == best_it

        df = state.datasets[market_name]
        feat_cols = bundle.get("feature_cols", FEATURE_COLUMNS)
        X_sample = df[feat_cols].iloc[-min(250, len(df)) :]
        X_latest = X_sample.iloc[[-1]]
        pred_best = float(booster.predict(xgb.DMatrix(X_latest), iteration_range=(0, best_it))[0])

        explainer = shap.TreeExplainer(booster, X_sample)
        ev = float(np.ravel(explainer.expected_value)[0])
        sv = explainer.shap_values(X_latest)[0]
        assert abs((ev + float(sv.sum())) - pred_best) < 1e-4


def test_train_serve_overlay_parity(client: TestClient) -> None:
    """Live /predict allocation must match apply_continuous_vol_overlay on all 5 markets."""
    import numpy as np
    import xgboost as xgb

    from src.config import FEATURE_COLUMNS, MARKETS
    from src.walkforward import apply_continuous_vol_overlay

    state.cache._mem_rate.clear()
    for market_name, cfg in MARKETS.items():
        resp = client.get("/predict", params={"ticker": cfg.ticker, "lam": 0.5})
        assert resp.status_code == 200
        api_alloc = float(resp.json()["recommended_allocation_pct"])

        df_tail = state.datasets[market_name].iloc[-250:]
        bundle = state.models[(market_name, 0.5)]
        booster = bundle["booster"]
        best_it = int(bundle["best_iteration"])
        feat_cols = bundle.get("feature_cols", FEATURE_COLUMNS)
        preds_tail = booster.predict(xgb.DMatrix(df_tail[feat_cols]), iteration_range=(0, best_it))
        weights_tail = apply_continuous_vol_overlay(
            preds_tail,
            df_tail["Volatility_14d"].to_numpy(dtype=np.float64),
            df_tail["Close"].to_numpy(dtype=np.float64),
            df_tail["SMA_200"].to_numpy(dtype=np.float64),
            threshold=float(bundle["threshold"]),
            pred_std=max(float(bundle.get("val_pred_std", 0.002)), 1e-6),
            target_vol=float(bundle.get("target_vol", 0.16)),
            base_floor=float(bundle.get("base_floor", 0.55)),
            deadband=float(bundle.get("deadband", 0.15)),
        )
        expected_alloc = round(float(weights_tail[-1]) * 100.0, 1)
        assert abs(api_alloc - expected_alloc) <= 0.11


def test_cross_endpoint_crash_loss_parity(client: TestClient) -> None:
    """/scenarios covid_2020 and /simulate preset='covid_2020' must match crash loss exactly."""
    from src.config import MARKETS

    state.cache._mem_rate.clear()
    for cfg in MARKETS.values():
        sc = client.get(
            "/scenarios", params={"ticker": cfg.ticker, "capital": 10000, "lam": 0.5}
        ).json()
        sim = client.get(
            "/simulate",
            params={"ticker": cfg.ticker, "capital": 10000, "lam": 0.5, "preset": "covid_2020"},
        ).json()
        covid = next(r for r in sc["named_regimes"] if r["key"] == "covid_2020")
        for strat in ("Buy & Hold", "VN-LinEx Shield (Overlay)"):
            sc_loss = next(s["worst_crash_loss"] for s in covid["strategies"] if s["strategy"] == strat)
            sim_loss = next(s["worst_crash_loss"] for s in sim["strategies"] if s["strategy"] == strat)
            assert abs(sc_loss - sim_loss) <= 0.01


def test_bounded_lru_cache_and_empty_scenarios() -> None:
    """In-memory LRU cache must enforce maxsize=512; empty OOS scenarios must not crash."""
    import pandas as pd

    from src.api.cache import CacheAndRateLimiter
    from src.scenarios import compute_market_scenarios

    c = CacheAndRateLimiter(redis_url="redis://127.0.0.1:1/0", maxsize=512)
    for i in range(600):
        c.set_json(f"k:{i}", {"v": i})
    assert len(c._mem_cache) <= 512

    empty_df = pd.DataFrame(
        columns=["Actual", "pos_BuyHold", "pos_BH_voltarget", "pos_XGB_MSE_overlay", "pos_XGB_VNL_overlay"]
    )
    res = compute_market_scenarios(empty_df, 10000.0)
    assert res == {"tail_metrics": [], "named_regimes": []}


def test_news_risk_endpoint_mocked_and_offline_safe(client: TestClient, monkeypatch) -> None:
    """Verify /news-risk works offline via deterministic fallback and scores mocked headlines."""
    import src.news as news_mod

    state.cache._mem_rate.clear()
    state.cache.invalidate_prefix("news:")
    monkeypatch.setattr(news_mod, "_fetch_rss_headlines", lambda *a, **kw: (_ for _ in ()).throw(ConnectionError("offline")))
    monkeypatch.setattr(news_mod, "_fetch_gdelt_headlines", lambda *a, **kw: (_ for _ in ()).throw(ConnectionError("offline")))

    off_resp = client.get("/news-risk", params={"ticker": "^NSEI"})
    assert off_resp.status_code == 200
    off_data = off_resp.json()
    assert off_data["source_status"] == "offline_fallback"
    assert -10 <= off_data["news_risk_adjustment"] <= 15
    assert len(off_data["direct_headlines"]) == 3
    assert len(off_data["indirect_headlines"]) == 3
    assert all(h["spillover_note"] for h in off_data["direct_headlines"] + off_data["indirect_headlines"])

    # Clean English / non-Latin / truncation filter assertions
    assert news_mod._clean_and_validate_headline("India’s NIFTY rallies on RBI pause - Reuters", "Reuters") == (
        "India's NIFTY rallies on RBI pause",
        "Reuters",
    )
    assert news_mod._clean_and_validate_headline("U.S. yields hit 5%, and geopolit - 富途牛牛", "富途牛牛") is None
    assert news_mod._clean_and_validate_headline("Fed signals pause ahead of... ", "Yahoo Finance RSS") is None

    # Macro shock phrase-first scoring & hypothetical filter regressions
    shock_sent, shock_pol = news_mod.score_headline(
        "Oil Rises as Hormuz Attacks Keep Supply Risks Elevated, US Treasury Yields Climb Ahead of Jobs Data"
    )
    assert shock_sent == "Risk Alert"
    assert shock_pol < 0
    hyp_sent, hyp_pol = news_mod.score_headline(
        "If the Stock Market Crashes in 2027, This Vanguard ETF Could Be Among the Worst to Own"
    )
    assert hyp_sent == "Neutral"
    assert hyp_pol == 0.0

    # Mock live RSS & GDELT feeds with duplicates + Risk Alert terms
    state.cache.invalidate_prefix("news:")
    state.cache.invalidate_prefix("predict:")

    def _mock_rss(url, source_fallback, market_name, bucket, timeout=1.5):
        return [
            news_mod._format_headline("NIFTY plunges amid hawkish inflation surge and selloff", "MockRSS", "", "https://example.com/1", market_name, bucket),
            news_mod._format_headline("NIFTY plunges amid hawkish inflation surge and selloff!", "MockRSSDup", "", "https://example.com/1d", market_name, bucket),
            news_mod._format_headline("RBI signals cautious outlook on domestic volatility spike", "MockRSS", "", "https://example.com/2", market_name, bucket),
        ]

    def _mock_gdelt(query, market_name, timeout=1.5):
        return [
            news_mod._format_headline("Crude oil spikes on OPEC conflict and tariff crisis", "MockGDELT", "", "https://example.com/3", market_name, "indirect"),
            news_mod._format_headline("US Treasury yield spike triggers emerging market outflow", "MockGDELT", "", "https://example.com/4", market_name, "indirect"),
        ]

    monkeypatch.setattr(news_mod, "_fetch_rss_headlines", _mock_rss)
    monkeypatch.setattr(news_mod, "_fetch_gdelt_headlines", _mock_gdelt)

    live_resp = client.get("/news-risk", params={"ticker": "^NSEI"})
    assert live_resp.status_code == 200
    live = live_resp.json()
    assert live["source_status"] == "live"
    assert len(live["direct_headlines"]) == 2
    assert len(live["indirect_headlines"]) == 2
    assert live["news_risk_adjustment"] > 0
    assert any(h["sentiment"] == "Risk Alert" for h in live["direct_headlines"] + live["indirect_headlines"])

    pred = client.get("/predict", params={"ticker": "^NSEI", "lam": 0.5}).json()
    assert 0 <= pred["quant_danger_score"] <= 100
    assert -10 <= pred["news_risk_adjustment"] <= 15
    assert 0 <= pred["combined_danger_score"] <= 100
    assert pred["combined_danger_score"] == min(100, max(0, pred["quant_danger_score"] + pred["news_risk_adjustment"]))


def test_model_feedback_endpoint(client: TestClient) -> None:
    """Verify /model-feedback returns bounded lagged accuracy, confidence, and cache HIT."""
    state.cache._mem_rate.clear()
    state.cache.invalidate_prefix("feedback:")

    r_miss = client.get("/model-feedback", params={"ticker": "^NSEI", "lam": 0.5})
    assert r_miss.status_code == 200
    fb = r_miss.json()
    assert fb["cache_status"] == "MISS"
    assert 0.0 <= fb["trailing_30d_hit_rate"] <= 1.0
    assert fb["rolling_mae_30d"] >= 0.0
    assert 0.5 <= fb["adaptive_confidence_multiplier"] <= 1.0
    assert len(fb["last_trained_date"]) >= 8
    assert fb["drift_status"] in {"normal", "watch", "retrain_recommended"}

    r_hit = client.get("/model-feedback", params={"ticker": "^NSEI", "lam": 0.5})
    assert r_hit.status_code == 200
    assert r_hit.json()["cache_status"] == "HIT"
    assert r_hit.json()["latency_ms"] < 50.0


def test_pipeline_retrain_auth_and_execution(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Verify /pipeline/retrain auth enforcement and isolated expanding-window retrain execution."""
    import pandas as pd

    import src.api.main as main_mod
    import src.features as features_mod
    import src.walkforward as walkforward_mod
    from src.config import RAW_DATA_DIR

    state.cache._mem_rate.clear()
    assert client.post("/pipeline/retrain").status_code == 401
    assert client.post("/pipeline/retrain", headers={"X-API-Key": "wrong-key"}).status_code == 403

    # Warm predict cache so we can verify invalidation
    client.get("/predict", params={"ticker": "^NSEI", "lam": 0.5})

    tmp_proc_dir = tmp_path / "processed"
    tmp_models_dir = tmp_path / "models"
    monkeypatch.setattr(features_mod, "PROCESSED_DATA_DIR", tmp_proc_dir)
    monkeypatch.setattr(walkforward_mod, "MODELS_DIR", tmp_models_dir)
    monkeypatch.setattr(
        main_mod,
        "download_market_data",
        lambda cfg, **kw: pd.read_parquet(RAW_DATA_DIR / f"{cfg.name}_raw.parquet"),
    )
    monkeypatch.setattr(main_mod, "log_experiment_run", lambda **kw: "mock-mlflow-run-001")

    orig_ds = state.datasets.get("NIFTY50")
    orig_path = state.available_model_paths.get(("NIFTY50", 0.5))
    orig_model = state.models.get(("NIFTY50", 0.5))

    try:
        r_ok = client.post(
            "/pipeline/retrain",
            params={"ticker": "^NSEI", "lam": 0.5},
            headers={"X-API-Key": ADMIN_API_KEY},
        )
        assert r_ok.status_code == 200
        body = r_ok.json()
        assert body["status"] == "retrained"
        assert len(body["retrained_markets"]) == 1
        item = body["retrained_markets"][0]
        assert item["market"] == "NIFTY50"
        assert item["best_iteration"] >= 10
        assert item["mlflow_run_id"] == "mock-mlflow-run-001"
        assert body["cache_keys_invalidated"] >= 1
        assert (tmp_proc_dir / "NIFTY50_features.parquet").exists()
        assert (tmp_models_dir / "NIFTY50_avp_lam0.50.joblib").exists()

        r_after = client.get("/predict", params={"ticker": "^NSEI", "lam": 0.5})
        assert r_after.status_code == 200
        assert r_after.json()["cache_status"] == "MISS"
    finally:
        if orig_ds is not None:
            state.datasets["NIFTY50"] = orig_ds
        if orig_path is not None:
            state.available_model_paths[("NIFTY50", 0.5)] = orig_path
        if orig_model is not None:
            state.models[("NIFTY50", 0.5)] = orig_model
        state.cache.invalidate_prefix("predict:")


def test_portfolio_mix_endpoint_valid_presets_and_validation(client: TestClient) -> None:
    """Verify POST /portfolio/mix across valid weights, presets, cache HIT, and 422 rejections."""
    import math

    state.cache._mem_rate.clear()
    state.cache.invalidate_prefix("portfolio_mix:")

    payload = {
        "weights": {"^NSEI": 40, "^GSPC": 30, "GLD": 30},
        "capital": 100000,
        "lam": 0.5,
        "preset": "full",
    }
    r_full = client.post("/portfolio/mix", json=payload)
    assert r_full.status_code == 200
    d_full = r_full.json()
    assert d_full["cache_status"] == "MISS"
    assert abs(sum(d_full["normalized_weights"].values()) - 1.0) < 1e-4
    assert 1 <= len(d_full["dates"]) <= 300
    assert len(d_full["series"]["Blended Buy & Hold"]) == len(d_full["dates"])
    assert len(d_full["series"]["Blended VN-LinEx Shield"]) == len(d_full["dates"])
    for block in (d_full["buy_hold"], d_full["vn_linex"]):
        assert math.isfinite(block["final_value"])
        assert math.isfinite(block["cagr_pct"])
        assert math.isfinite(block["sharpe"])
        assert math.isfinite(block["sortino"])
        assert math.isfinite(block["mdd_pct"])
        assert math.isfinite(block["cvar_95_pct"])
        assert block["diversification_benefit_mdd"] >= 0.0

    # Identical effective weights in [0, 1] scale must hit cache
    r_hit = client.post(
        "/portfolio/mix",
        json={"weights": {"^NSEI": 0.4, "^GSPC": 0.3, "GLD": 0.3}, "capital": 100000, "lam": 0.5, "preset": "full"},
    )
    assert r_hit.status_code == 200
    assert r_hit.json()["cache_status"] == "HIT"

    for preset in ("covid_2020", "rate_hikes_2022", "bull_2023_2024"):
        r_p = client.post("/portfolio/mix", json={**payload, "preset": preset})
        assert r_p.status_code == 200
        assert r_p.json()["preset"] == preset
        assert r_p.json()["days"] > 10

    # Validation checks -> 422
    assert client.post("/portfolio/mix", json={"weights": {"AAPL": 100}}).status_code == 422
    assert client.post("/portfolio/mix", json={"weights": {"^NSEI": 0, "^GSPC": 0}}).status_code == 422
    assert client.post("/portfolio/mix", json={"weights": {"^NSEI": -10, "^GSPC": 110}}).status_code == 422
    assert client.post("/portfolio/mix", json={"weights": {"^NSEI": 100}, "capital": 50}).status_code == 422


def test_portfolio_correlation_endpoint(client: TestClient) -> None:
    """Verify GET /portfolio/correlation returns symmetric 5x5 matrices with 1.0 diagonal."""
    state.cache._mem_rate.clear()
    state.cache.invalidate_prefix("portfolio_corr:")

    r_miss = client.get("/portfolio/correlation")
    assert r_miss.status_code == 200
    d = r_miss.json()
    assert d["cache_status"] == "MISS"
    assert len(d["takeaway"]) > 20

    for key in ("full_period", "crisis_regime"):
        block = d[key]
        mat = block["matrix"]
        assert len(block["tickers"]) == 5
        assert len(block["labels"]) == 5
        assert len(mat) == 5
        assert block["days"] > 50
        for i in range(5):
            assert len(mat[i]) == 5
            assert abs(mat[i][i] - 1.0) < 1e-6
            for j in range(5):
                assert -1.0 <= mat[i][j] <= 1.0
                assert abs(mat[i][j] - mat[j][i]) < 1e-6

    r_hit = client.get("/portfolio/correlation")
    assert r_hit.status_code == 200
    assert r_hit.json()["cache_status"] == "HIT"


def test_native_xgboost_treeshap_matches_shap_treeexplainer(client: TestClient) -> None:
    """Native XGBoost pred_contribs TreeSHAP must match shap.TreeExplainer within 1e-4."""
    import numpy as np

    from src.config import FEATURE_COLUMNS, MARKETS
    from src.explain import compute_shap_attributions

    for market_name in MARKETS:
        bundle = state.models[(market_name, 0.5)]
        booster = bundle["booster"]
        df = state.datasets[market_name]
        feat_cols = bundle.get("feature_cols", FEATURE_COLUMNS)
        X_sample = df[feat_cols].iloc[-min(250, len(df)) :]
        X_latest = X_sample.iloc[[-1]]

        native_out = compute_shap_attributions(
            booster, X_sample, X_latest, top_k=8, force_native=True
        )
        shap_out = compute_shap_attributions(
            booster, X_sample, X_latest, top_k=8, force_native=False
        )

        native_global = {d["feature"]: d["mean_abs_shap"] for d in native_out["global_importance"]}
        shap_global = {d["feature"]: d["mean_abs_shap"] for d in shap_out["global_importance"]}
        assert list(native_global.keys()) == list(shap_global.keys())
        for feat, native_val in native_global.items():
            assert np.isclose(native_val, shap_global[feat], atol=1e-4)

        native_local = {d["feature"]: d for d in native_out["local_drivers"]}
        shap_local = {d["feature"]: d for d in shap_out["local_drivers"]}
        assert list(native_local.keys()) == list(shap_local.keys())
        for feat, native_item in native_local.items():
            shap_item = shap_local[feat]
            assert native_item.keys() == shap_item.keys()
            assert native_item["human_label"] == shap_item["human_label"]
            assert np.isclose(native_item["shap_value"], shap_item["shap_value"], atol=1e-4)
            assert np.isclose(
                native_item["feature_value"], shap_item["feature_value"], atol=1e-6
            )


def test_low_memory_mode_lazy_lru_cache_and_health(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """LOW_MEMORY_MODE=1 must skip eager preload, enforce LRU maxsize=6, and still report 25 models."""
    from src.api.main import _load_artifacts, _nearest_model
    from src.config import LAMBDA_GRID, MARKETS

    monkeypatch.setenv("LOW_MEMORY_MODE", "1")
    try:
        _load_artifacts()
        assert len(state.models) == 0

        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        assert len(health_resp.json()["loaded_models"]) == len(MARKETS) * len(LAMBDA_GRID)

        probed_pairs = [
            ("NIFTY50", 0.0),
            ("NIFTY50", 0.25),
            ("NIFTY50", 0.5),
            ("BANKNIFTY", 0.5),
            ("SP500", 0.5),
            ("QQQ", 0.5),
            ("GLD", 0.5),
            ("GLD", 1.0),
        ]
        for m_name, lam_val in probed_pairs:
            bundle = _nearest_model(m_name, lam_val)
            assert "booster" in bundle
            assert len(state.models) <= 6

        assert len(state.models) == 6
    finally:
        monkeypatch.delenv("LOW_MEMORY_MODE", raising=False)
        _load_artifacts()


def test_benchmarks_updates_full_oos_for_non_default_lambda(client: TestClient) -> None:
    """GET /metrics/benchmarks?lam=1.0 must update full_oos VN-LinEx metrics to match lambda_ablation."""
    state.cache._mem_rate.clear()
    r05 = client.get("/metrics/benchmarks", params={"ticker": "^NSEI", "lam": 0.5})
    r10 = client.get("/metrics/benchmarks", params={"ticker": "^NSEI", "lam": 1.0})
    assert r05.status_code == 200
    assert r10.status_code == 200

    d05 = r05.json()
    d10 = r10.json()
    vnl_05 = next(r for r in d05["full_oos"] if r["Strategy"] == "XGBoost (VN-LinEx) [Overlay]")
    vnl_10 = next(r for r in d10["full_oos"] if r["Strategy"] == "XGBoost (VN-LinEx) [Overlay]")
    abl_10 = next(
        r for r in d10["lambda_ablation"] if r["Mode"] == "Overlay" and abs(float(r["Lambda"]) - 1.0) < 1e-6
    )

    assert abs(float(vnl_10["CAGR"]) - float(abl_10["CAGR"])) < 1e-6
    assert abs(float(vnl_10["MDD"]) - float(abl_10["MDD"])) < 1e-6
    assert abs(float(vnl_10["Sharpe"]) - float(abl_10["Sharpe"])) < 1e-6
    assert abs(float(vnl_10["CAGR"]) - float(vnl_05["CAGR"])) > 1e-4


def test_predict_combined_danger_tier_and_brief_parity(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """/predict danger_score, danger_label, and plain_english_brief must match combined_danger_score tier."""
    import src.api.main as main_mod

    state.cache._mem_rate.clear()
    state.cache.invalidate_prefix("predict:")
    monkeypatch.setattr(
        main_mod,
        "_get_cached_news_risk",
        lambda market: ({"news_risk_adjustment": 15}, "MISS"),
    )

    try:
        resp = client.get("/predict", params={"ticker": "^GSPC", "lam": 0.5})
        assert resp.status_code == 200
        d = resp.json()
        comb = int(d["combined_danger_score"])
        exp_label = "High Danger" if comb >= 65 else ("Caution" if comb >= 35 else "Calm")
        assert d["danger_score"] == comb
        assert d["danger_label"] == exp_label
        assert f"{comb}/100 ({exp_label})" in d["plain_english_brief"]
    finally:
        state.cache.invalidate_prefix("predict:")
