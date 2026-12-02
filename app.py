"""Dark-themed Streamlit + Plotly Quantitative Risk & Regime Dashboard."""
from __future__ import annotations

import os

import httpx
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000")

st.set_page_config(
    page_title="QuantRisk AVP-Loss Platform",
    page_icon="📉",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
    .stApp { background-color: #0b0f19; color: #e2e8f0; }
    .badge-row { display: flex; flex-wrap: wrap; gap: 10px; margin-bottom: 14px; }
    .badge {
        background: #131b2e; border: 1px solid #26344f; border-radius: 999px;
        padding: 4px 12px; font-size: 0.78rem; color: #93c5fd; font-weight: 600;
    }
    .badge-warn { border-color: #f59e0b; color: #fcd34d; }
    .badge-ok { border-color: #10b981; color: #6ee7b7; }
    .brief-card {
        background: linear-gradient(135deg, #111827 0%, #0f172a 100%);
        border: 1px solid #1e293b; border-left: 4px solid #10b981;
        border-radius: 10px; padding: 16px 20px; margin-bottom: 16px;
    }
    .disclaimer-bar {
        background: #1e1b2e; border: 1px solid #4c1d95; border-radius: 8px;
        padding: 10px 14px; font-size: 0.82rem; color: #ddd6fe; margin-bottom: 16px;
    }
</style>
""",
    unsafe_allow_html=True,
)


def _fetch_json(path: str, params: dict | None = None) -> dict | None:
    try:
        with httpx.Client(timeout=5.0) as client:
            resp = client.get(f"{API_BASE_URL}{path}", params=params)
            resp.raise_for_status()
            return resp.json()
    except Exception as exc:
        st.error(f"FastAPI backend unreachable at `{API_BASE_URL}{path}` ({exc}). Start `uvicorn src.api.main:app`.")
        return None


with st.sidebar:
    st.title("QuantRisk Controls")
    ticker = st.selectbox("Market Index", options=["^NSEI", "^GSPC"], index=0)
    lam = st.select_slider(
        "AVP Risk-Aversion (λ)",
        options=[0.0, 0.25, 0.5, 1.0, 2.5],
        value=0.5,
    )
    generate_brief = st.button("Generate 1-Click Risk Brief", use_container_width=True)
    st.caption("All predictions served from pre-trained walk-forward `.joblib` artifacts.")

health = _fetch_json("/health")
pred = _fetch_json("/predict", params={"ticker": ticker, "lam": lam})
bench = _fetch_json("/metrics/benchmarks", params={"ticker": ticker})

if pred is None or bench is None:
    st.stop()

drift_status = pred["drift"]["status"]
drift_badge_cls = "badge-ok" if drift_status == "normal" else "badge-warn"
db_label = health["db_backend"] if health else "unknown"
cache_label = f"{pred['latency_ms']:.1f}ms ({pred['cache_status']})"

st.markdown(
    f"""
<div class="badge-row">
    <span class="badge badge-ok">Read-Only • Zero PII</span>
    <span class="badge badge-ok">Walk-Forward Verified (Purge=1d)</span>
    <span class="badge {drift_badge_cls}">Drift: {drift_status}</span>
    <span class="badge">API: {cache_label}</span>
    <span class="badge">DB: {db_label}</span>
</div>
<div class="disclaimer-bar">
    <strong>Research Disclaimer:</strong> {pred['disclaimer']}
</div>
""",
    unsafe_allow_html=True,
)

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "Live Regime & Risk Brief",
        "Side-by-Side Model Matrix",
        "Lambda Pareto & Crisis Stress Tests",
        "Explainability & System Health",
    ]
)

with tab1:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Signal", pred["signal"])
    c2.metric("Predicted 1d Log Return", f"{pred['predicted_return']*100:+.3f}%", f"Thr: {pred['calibrated_threshold']*100:+.3f}%")
    c3.metric("14d Annualized Vol", f"{pred['volatility_14d']*100:.2f}%", pred["volatility_regime"])
    c4.metric("Implied Vol (VIX)", f"{pred['vix_close']:.2f}", f"As of {pred['as_of_date']}")

    if pred.get("uncertainty_guardrail"):
        st.warning(f"Guardrail Active: {pred['uncertainty_guardrail']}")

    if generate_brief or pred is not None:
        top3 = ", ".join(
            f"`{d['feature']}` ({d['shap_value']:+.5f})" for d in pred["top_shap_drivers"][:3]
        )
        st.markdown(
            f"""
<div class="brief-card">
    <h4 style="margin-top:0;color:#6ee7b7;">Executive Analytical Risk Brief — {pred['market']} ({ticker})</h4>
    <ul>
        <li><strong>Regime & Signal:</strong> As of <strong>{pred['as_of_date']}</strong>, the calibrated AVP-Loss model (λ={pred['lam']:.2f}) outputs <strong>{pred['signal']}</strong> with 14-day realized volatility at <strong>{pred['volatility_14d']*100:.2f}%</strong> ({pred['volatility_regime']}).</li>
        <li><strong>Distribution Drift:</strong> Trailing 60-day return K-S test status is <strong>{drift_status}</strong> (p={pred['drift']['ks_p_value']:.4f}, normalized Wasserstein={pred['drift']['normalized_drift_score']:.3f}).</li>
        <li><strong>Primary SHAP Drivers:</strong> {top3}.</li>
    </ul>
</div>
""",
            unsafe_allow_html=True,
        )

    eq_data = bench["equity_series"]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.65, 0.35], vertical_spacing=0.08)
    colors = {
        "Buy & Hold": "#64748b",
        "SMA-200 Filter": "#38bdf8",
        "XGBoost (MSE) [Cal]": "#f59e0b",
        "XGBoost (AVP) [Overlay]": "#10b981",
    }
    for name, series in eq_data["equity"].items():
        fig.add_trace(
            go.Scatter(
                x=eq_data["dates"],
                y=series,
                name=name,
                line={"color": colors.get(name, "#a78bfa"), "width": 2},
            ),
            row=1,
            col=1,
        )
    for name, dd in eq_data["drawdown_pct"].items():
        fig.add_trace(
            go.Scatter(
                x=eq_data["dates"],
                y=dd,
                name=f"{name} DD%",
                showlegend=False,
                line={"color": colors.get(name, "#a78bfa"), "width": 1.4},
            ),
            row=2,
            col=1,
        )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0b0f19",
        plot_bgcolor="#111827",
        height=560,
        title=f"{bench['market']} Out-of-Sample Net Equity & Drawdown (10 bps Cost)",
    )
    fig.update_yaxes(title_text="Growth of $1", row=1, col=1)
    fig.update_yaxes(title_text="Drawdown (%)", row=2, col=1)
    st.plotly_chart(fig, use_container_width=True)

with tab2:
    st.subheader("Full Out-of-Sample 6-Strategy Benchmark (10 bps Transaction Cost)")
    full_df = pd.DataFrame(bench["full_oos"])
    show_cols = [
        "Strategy", "Days", "CAGR", "Ann_Vol", "Sharpe", "Sortino",
        "Calmar", "MDD", "Exposure", "Downside_Hit", "Annual_Turnover", "Trades", "DM_PVal_vs_MSE",
    ]
    st.dataframe(
        full_df[show_cols].style.format(
            {
                "CAGR": "{:.2%}",
                "Ann_Vol": "{:.2%}",
                "Sharpe": "{:.3f}",
                "Sortino": "{:.3f}",
                "Calmar": "{:.3f}",
                "MDD": "{:.2%}",
                "Exposure": "{:.1%}",
                "Downside_Hit": "{:.1%}",
                "Annual_Turnover": "{:.2f}x",
                "Trades": "{:.0f}",
                "DM_PVal_vs_MSE": "{:.4f}",
            }
        ),
        use_container_width=True,
    )

with tab3:
    col_l, col_r = st.columns(2)
    with col_l:
        st.subheader("Return vs. Max Drawdown Pareto (Overlay Mode)")
        abl_df = pd.DataFrame(bench["lambda_ablation"])
        ov_df = abl_df[abl_df["Mode"] == "Overlay"].sort_values("Lambda")
        p_fig = go.Figure()
        p_fig.add_trace(
            go.Scatter(
                x=ov_df["MDD"] * 100.0,
                y=ov_df["CAGR"] * 100.0,
                mode="lines+markers+text",
                text=[f"λ={x:.2f}" for x in ov_df["Lambda"]],
                textposition="top center",
                marker={"size": 10, "color": "#10b981"},
                line={"color": "#10b981", "width": 2},
            )
        )
        p_fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="#0b0f19",
            plot_bgcolor="#111827",
            xaxis_title="Maximum Drawdown (%) [Closer to 0 is better]",
            yaxis_title="Net CAGR (%)",
            height=420,
        )
        st.plotly_chart(p_fig, use_container_width=True)

    with col_r:
        st.subheader("Crisis Regime Stress Tests (2020 COVID & 2022 Rate Hikes)")
        crisis_df = pd.DataFrame(bench["crisis_regimes"])
        c_cols = ["Regime", "Strategy", "CAGR", "Sortino", "MDD", "Exposure", "Annual_Turnover"]
        st.dataframe(
            crisis_df[c_cols].style.format(
                {
                    "CAGR": "{:.2%}",
                    "Sortino": "{:.3f}",
                    "MDD": "{:.2%}",
                    "Exposure": "{:.1%}",
                    "Annual_Turnover": "{:.2f}x",
                }
            ),
            use_container_width=True,
            height=420,
        )

with tab4:
    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Local SHAP Feature Attributions (Latest Observation)")
        shap_df = pd.DataFrame(pred["top_shap_drivers"])
        s_fig = go.Figure(
            go.Bar(
                x=shap_df["shap_value"],
                y=shap_df["feature"],
                orientation="h",
                marker_color=["#10b981" if v >= 0 else "#ef4444" for v in shap_df["shap_value"]],
            )
        )
        s_fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="#0b0f19",
            plot_bgcolor="#111827",
            yaxis={"autorange": "reversed"},
            xaxis_title="SHAP Value (Impact on Predicted Log Return)",
            height=380,
        )
        st.plotly_chart(s_fig, use_container_width=True)

    with col_b:
        st.subheader("System Health & Drift Telemetry")
        st.json({"health": health, "drift": pred["drift"]})
