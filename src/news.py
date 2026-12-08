"""Direct + indirect macro news spillover radar (strictly separated from price backtests)."""
from __future__ import annotations

import logging
import re
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from email.utils import parsedate_to_datetime
from typing import Any, Literal
from urllib.parse import quote_plus

import httpx
import numpy as np

logger = logging.getLogger(__name__)

_NON_LATIN_RE = re.compile(
    r"[\u0400-\u04FF\u0600-\u06FF\u0900-\u097F\u3040-\u30FF\u3400-\u9FFF\uAC00-\uD7AF\uF900-\uFAFF]"
)

NEWS_CACHE_TTL_SECONDS: int = 1800  # 30-minute TTL cache

SentimentLabel = Literal["Positive", "Neutral", "Risk Alert"]
NewsBucket = Literal["direct", "indirect"]

_MACRO_SHOCK_PHRASES: dict[str, float] = {
    "oil rises": 1.8,
    "oil surges": 2.0,
    "crude rises": 1.8,
    "crude surges": 2.0,
    "yields climb": 1.7,
    "yields rise": 1.7,
    "yields surge": 1.9,
    "hormuz": 2.0,
    "attacks": 1.8,
    "supply risks": 1.7,
    "supply risk": 1.7,
    "rate hike": 1.7,
    "geopolitical": 1.5,
    "tariffs": 1.5,
    "tariff": 1.5,
    "sanctions": 1.6,
    "recession": 2.0,
    "inflation jumps": 1.9,
}

_RISK_TERMS: dict[str, float] = {
    "crash": 2.0,
    "plunge": 2.0,
    "slump": 1.6,
    "selloff": 1.8,
    "sell-off": 1.8,
    "recession": 2.0,
    "crisis": 2.0,
    "default": 2.0,
    "war": 2.0,
    "conflict": 1.6,
    "sanctions": 1.6,
    "tariff": 1.5,
    "tariffs": 1.5,
    "hawkish": 1.6,
    "rate hike": 1.7,
    "oil spike": 1.7,
    "opec": 1.1,
    "inflation surge": 1.8,
    "yield spike": 1.6,
    "downgrade": 1.6,
    "outflow": 1.5,
    "volatility spike": 1.6,
    "uncertainty": 1.1,
    "tumbles": 1.7,
    "drops": 1.2,
    "falls": 1.0,
    "fear": 1.2,
    "risk-off": 1.5,
    "depreciates": 1.4,
    "pressure": 0.9,
}

_POSITIVE_TERMS: dict[str, float] = {
    "rally": 1.6,
    "surge": 1.5,
    "soars": 1.7,
    "beats": 1.5,
    "upgrade": 1.5,
    "rate cut": 1.7,
    "easing": 1.4,
    "growth": 1.1,
    "record high": 1.7,
    "inflow": 1.4,
    "disinflation": 1.6,
    "stimulus": 1.4,
    "cooling inflation": 1.7,
    "rebound": 1.5,
    "expansion": 1.2,
    "resilient": 1.2,
    "optimism": 1.3,
    "gains": 1.2,
    "rises": 1.0,
}

_MARKET_DIRECT_QUERIES: dict[str, tuple[str, str]] = {
    "NIFTY50": ("^NSEI", "NIFTY 50 RBI India stock market earnings"),
    "BANKNIFTY": ("^NSEBANK", "Bank Nifty RBI banking credit India HDFC ICICI"),
    "SP500": ("^GSPC", "S&P 500 Federal Reserve US stock market earnings"),
    "QQQ": ("QQQ", "NASDAQ 100 QQQ Big Tech semiconductor AI earnings"),
    "GLD": ("GLD", "Gold price GLD central bank gold reserves real yields"),
}

_INDIRECT_GDELT_QUERY = (
    "(crude oil OR OPEC OR US tariffs OR treasury yields OR geopolitical conflict "
    "OR USD INR OR global inflation) sourcelang:english"
)
_INDIRECT_RSS_QUERY = "crude oil OPEC OR US tariffs OR Treasury yields OR USD INR OR geopolitical risk"


def score_headline(title: str) -> tuple[SentimentLabel, float]:
    """Score headline polarity using phrase-first macro shock rules and a CPU lexicon."""
    lower = re.sub(r"\s+", " ", title.strip().lower())
    if lower.startswith("if "):
        return "Neutral", 0.0

    risk_hits = 0.0
    pos_scan = lower
    for phrase, weight in sorted(_MACRO_SHOCK_PHRASES.items(), key=lambda kv: -len(kv[0])):
        if phrase in pos_scan:
            risk_hits += weight
            pos_scan = pos_scan.replace(phrase, " ")

    for term, weight in _RISK_TERMS.items():
        if term not in _MACRO_SHOCK_PHRASES and term in pos_scan:
            risk_hits += weight

    pos_hits = sum(w for term, w in _POSITIVE_TERMS.items() if term in pos_scan)
    net = float(pos_hits - risk_hits)
    polarity = float(np.clip(net / 3.0, -1.0, 1.0))
    if risk_hits >= pos_hits + 0.8:
        return "Risk Alert", round(min(-0.2, polarity), 3)
    if pos_hits >= risk_hits + 0.8:
        return "Positive", round(max(0.2, polarity), 3)
    return "Neutral", round(polarity, 3)


def build_spillover_note(title: str, market_name: str, bucket: NewsBucket) -> str:
    """Attach a concise 1-line plain-English transmission explanation for live headlines."""
    lower = title.lower()
    if bucket == "direct":
        if "rbi" in lower or "fed" in lower or "rate" in lower or "central bank" in lower:
            return f"Direct monetary policy catalyst shaping liquidity and discount rates for {market_name}."
        if "earnings" in lower or "profit" in lower or "revenue" in lower:
            return f"Direct index earnings momentum affecting valuation multiples in {market_name}."
        if "bank" in lower or "credit" in lower:
            return f"Direct banking-sector credit and margin driver for {market_name}."
        return f"Direct domestic market sentiment and institutional flow driver for {market_name}."

    is_india = market_name in {"NIFTY50", "BANKNIFTY"}
    is_gold = market_name == "GLD"
    if any(k in lower for k in ("oil", "opec", "crude", "brent")):
        if is_india:
            return "Crude price swings alter India's import bill, CPI inflation, and RBI rate flexibility."
        if is_gold:
            return "Oil shocks stoke global inflation expectations, often boosting safe-haven gold demand."
        return "Energy cost changes feed headline inflation and corporate margin pressure globally."
    if any(k in lower for k in ("tariff", "trade", "sanction")):
        return (
            "Trade barriers raise supply-chain costs and currency volatility, lifting cross-border equity risk."
        )
    if any(k in lower for k in ("yield", "treasury", "bond", "fed")):
        if is_gold:
            return "Higher US real yields raise gold's opportunity cost; falling yields support bullion."
        if is_india:
            return "US yield moves drive global FII capital flows into or out of Indian equities."
        return "Treasury yield shifts directly reprice equity duration, especially US tech multiples."
    if any(k in lower for k in ("war", "conflict", "geopolit", "missile", "strike")):
        if is_gold:
            return "Geopolitical escalations typically trigger defensive safe-haven flows into Gold."
        return "Geopolitical shocks drive global risk-off positioning, crude spikes, and higher equity vol."
    if any(k in lower for k in ("inr", "rupee", "dollar", "fx", "forex")):
        return "Stronger USD / weaker INR tightens imported inflation and foreign portfolio appetite."
    return f"Global macro spillover channel affecting cross-asset volatility and risk appetite in {market_name}."


def deduplicate_headlines(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Deduplicate headlines using normalized alphanumeric prefixes."""
    seen: set[str] = set()
    unique: list[dict[str, Any]] = []
    for item in items:
        norm = re.sub(r"[^a-z0-9 ]", "", str(item.get("title", "")).lower())
        norm = re.sub(r"\s+", " ", norm).strip()
        key = norm[:52]
        if not key or key in seen:
            continue
        seen.add(key)
        unique.append(item)
    return unique


def compute_news_risk_adjustment(headlines: list[dict[str, Any]]) -> int:
    """Compute bounded [-10, +15] danger-score adjustment from headline sentiment mix."""
    alerts = sum(1 for h in headlines if h.get("sentiment") == "Risk Alert")
    positives = sum(1 for h in headlines if h.get("sentiment") == "Positive")
    raw = alerts * 3.5 - positives * 2.5
    return int(np.clip(round(raw), -10, 15))


def _normalize_ascii_punctuation(text: str) -> str:
    cleaned = (
        text.replace("’", "'")
        .replace("‘", "'")
        .replace("“", '"')
        .replace("”", '"')
        .replace("—", "-")
        .replace("–", "-")
    )
    return re.sub(r"\s+", " ", cleaned).strip()


def _clean_and_validate_headline(title: str, source: str) -> tuple[str, str] | None:
    """Reject non-English or mid-word truncated headlines and normalize punctuation."""
    clean_title = _normalize_ascii_punctuation(title)
    clean_source = _normalize_ascii_punctuation(source) or "Financial Feed"
    if not clean_title or _NON_LATIN_RE.search(clean_title) or _NON_LATIN_RE.search(clean_source):
        return None
    if "..." in clean_title or "\u2026" in clean_title:
        return None

    # Strip trailing " - Source" suffix if non-ASCII or redundant
    if " - " in clean_title:
        head, tail = clean_title.rsplit(" - ", 1)
        if _NON_LATIN_RE.search(tail) or tail.lower() == clean_source.lower() or clean_source.lower() in tail.lower():
            clean_title = head.strip()

    if not clean_title or clean_title.endswith(("-", "|", ",", ";", ":")):
        return None
    # GDELT occasionally hard-cuts long descriptions around 200+ chars mid-word
    if len(clean_title) >= 200 and clean_title[-1] not in {".", "!", "?", '"', "'", ")"}:
        return None
    return clean_title, clean_source


def _format_headline(
    title: str,
    source: str,
    published_at: str,
    url: str,
    market_name: str,
    bucket: NewsBucket,
    sentiment_override: SentimentLabel | None = None,
) -> dict[str, Any]:
    sent, pol = score_headline(title)
    if sentiment_override is not None:
        sent = sentiment_override
        pol = 0.0 if sentiment_override == "Neutral" else pol
    return {
        "title": title.strip(),
        "source": source.strip() or "Financial Feed",
        "published_at": published_at.strip() or datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
        "url": url.strip(),
        "bucket": bucket,
        "sentiment": sent,
        "polarity_score": float(pol),
        "spillover_note": build_spillover_note(title, market_name, bucket),
    }


def _fetch_rss_headlines(
    url: str,
    source_fallback: str,
    market_name: str,
    bucket: NewsBucket,
    timeout: float = 2.0,
) -> list[dict[str, Any]]:
    resp = httpx.get(
        url,
        timeout=timeout,
        headers={"User-Agent": "QuantRisk-EDI-Research/1.0"},
        follow_redirects=True,
    )
    resp.raise_for_status()
    root = ET.fromstring(resp.text)
    now_utc = datetime.now(UTC)
    cutoff = now_utc - timedelta(days=30)
    recent_items: list[dict[str, Any]] = []
    all_items: list[dict[str, Any]] = []
    for elem in root.findall(".//item")[:10]:
        raw_title = (elem.findtext("title") or "").strip()
        if not raw_title:
            continue
        link = (elem.findtext("link") or "").strip()
        pub = (elem.findtext("pubDate") or "").strip()
        src_el = elem.find("source")
        raw_src = src_el.text.strip() if (src_el is not None and src_el.text) else source_fallback
        cleaned = _clean_and_validate_headline(raw_title, raw_src)
        if cleaned is None:
            continue
        title, src = cleaned
        formatted = _format_headline(title, src, pub, link, market_name, bucket)
        all_items.append(formatted)
        is_recent = True
        if pub:
            try:
                dt = parsedate_to_datetime(pub)
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=UTC)
                is_recent = dt >= cutoff
            except (TypeError, ValueError):
                is_recent = True
        if is_recent:
            recent_items.append(formatted)
    return recent_items if recent_items else all_items


def _fetch_gdelt_headlines(
    query: str,
    market_name: str,
    timeout: float = 2.0,
) -> list[dict[str, Any]]:
    url = (
        "https://api.gdeltproject.org/api/v2/doc/doc"
        f"?query={quote_plus(query)}&mode=artlist&maxrecords=15&format=json&timespan=3d"
    )
    resp = httpx.get(
        url,
        timeout=timeout,
        headers={"User-Agent": "QuantRisk-EDI-Research/1.0"},
        follow_redirects=True,
    )
    resp.raise_for_status()
    data = resp.json()
    articles = data.get("articles") or []
    items: list[dict[str, Any]] = []
    for art in articles[:12]:
        lang = str(art.get("language") or "").strip().lower()
        if lang and lang not in {"english", "en"}:
            continue
        raw_title = str(art.get("title") or "").strip()
        if not raw_title:
            continue
        raw_src = str(art.get("domain") or "GDELT Global").strip()
        cleaned = _clean_and_validate_headline(raw_title, raw_src)
        if cleaned is None:
            continue
        title, src = cleaned
        pub = str(art.get("seendate") or "").strip()
        link = str(art.get("url") or "").strip()
        items.append(_format_headline(title, src, pub, link, market_name, "indirect"))
    return items


def _offline_fallback_headlines(market_name: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    direct_titles = {
        "NIFTY50": [
            "NIFTY 50 domestic institutional flows and RBI policy stance watchlist",
            "Large-cap Indian corporate earnings and margin guidance monitor",
            "NSE index volatility regime and banking weight concentration watch",
        ],
        "BANKNIFTY": [
            "Bank Nifty credit growth, NIM trends, and RBI liquidity watch",
            "Private and PSU bank asset-quality & deposit mobilization update",
            "Domestic short-term rate expectations and banking beta monitor",
        ],
        "SP500": [
            "S&P 500 breadth, Federal Reserve rate path, and corporate earnings watch",
            "US macro employment, CPI print, and equity risk-premium monitor",
            "Defensive vs cyclical sector rotation across US large-cap equities",
        ],
        "QQQ": [
            "NASDAQ-100 AI capex cycle and semiconductor margin guidance watch",
            "Big Tech earnings sensitivity to US long-duration discount rates",
            "Growth-factor valuation multiples and tech volatility monitor",
        ],
        "GLD": [
            "Central bank gold reserve accumulation and sovereign hedge demand watch",
            "US real TIPS yields and bullion carry dynamics monitor",
            "Physical gold ETF inflows vs speculative futures positioning watch",
        ],
    }
    indirect_titles = [
        "Crude oil & OPEC supply discipline spillover into global CPI inflation",
        "US Treasury yield curve shifts and global foreign-exchange (USD/INR) liquidity",
        "Global tariffs & geopolitical tension watch affecting cross-asset volatility",
    ]
    now_str = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    direct = [
        _format_headline(
            t,
            "Offline Baseline Monitor",
            now_str,
            "",
            market_name,
            "direct",
            sentiment_override="Neutral",
        )
        for t in direct_titles.get(market_name, direct_titles["SP500"])
    ]
    indirect = [
        _format_headline(
            t,
            "Offline Baseline Monitor",
            now_str,
            "",
            market_name,
            "indirect",
            sentiment_override="Neutral",
        )
        for t in indirect_titles
    ]
    return direct, indirect


def get_market_news_risk(
    market_name: str,
    allow_network: bool = True,
    timeout: float = 1.5,
) -> dict[str, Any]:
    """Fetch, score, deduplicate, and summarize Direct + Indirect macro news risk."""
    yahoo_sym, direct_query = _MARKET_DIRECT_QUERIES.get(
        market_name, ("^GSPC", "S&P 500 Federal Reserve stock market")
    )

    direct_raw: list[dict[str, Any]] = []
    indirect_raw: list[dict[str, Any]] = []

    if allow_network:
        yahoo_url = (
            f"https://feeds.finance.yahoo.com/rss/2.0/headline?s={quote_plus(yahoo_sym)}&region=US&lang=en-US"
        )
        gnews_direct_url = (
            f"https://news.google.com/rss/search?q={quote_plus(f'{direct_query} when:14d')}&hl=en-US&gl=US&ceid=US:en"
        )
        gnews_macro_url = (
            f"https://news.google.com/rss/search?q={quote_plus(f'{_INDIRECT_RSS_QUERY} when:14d')}&hl=en-US&gl=US&ceid=US:en"
        )

        def _safe_rss(url: str, label: str, bucket: NewsBucket) -> list[dict[str, Any]]:
            try:
                return _fetch_rss_headlines(url, label, market_name, bucket, timeout=timeout)
            except Exception as exc:
                logger.warning("RSS feed fetch failed (%s, %s): %s", market_name, label, exc)
                return []

        def _safe_gdelt() -> list[dict[str, Any]]:
            try:
                return _fetch_gdelt_headlines(_INDIRECT_GDELT_QUERY, market_name, timeout=timeout)
            except Exception as exc:
                logger.warning("GDELT feed fetch failed (%s): %s", market_name, exc)
                return []

        with ThreadPoolExecutor(max_workers=4) as pool:
            f_yh = pool.submit(_safe_rss, yahoo_url, "Yahoo Finance RSS", "direct")
            f_gn_d = pool.submit(_safe_rss, gnews_direct_url, "Google News RSS", "direct")
            f_gd = pool.submit(_safe_gdelt)
            f_gn_i = pool.submit(_safe_rss, gnews_macro_url, "Google News Macro", "indirect")
            direct_raw.extend(f_yh.result())
            direct_raw.extend(f_gn_d.result())
            indirect_raw.extend(f_gd.result())
            if len(indirect_raw) < 3:
                indirect_raw.extend(f_gn_i.result())

    direct_clean = deduplicate_headlines(direct_raw)[:3]
    indirect_clean = deduplicate_headlines(direct_clean + indirect_raw)
    direct_titles_set = {d["title"] for d in direct_clean}
    indirect_only = [h for h in indirect_clean if h["title"] not in direct_titles_set][:3]

    fb_direct, fb_indirect = _offline_fallback_headlines(market_name)
    if direct_clean and indirect_only:
        source_status = "live"
    elif direct_clean or indirect_only:
        source_status = "partial"
    else:
        source_status = "offline_fallback"

    if not direct_clean:
        direct_clean = fb_direct
    if not indirect_only:
        indirect_only = fb_indirect

    all_items = direct_clean + indirect_only
    adj = 0 if source_status == "offline_fallback" else compute_news_risk_adjustment(all_items)
    alerts = sum(1 for h in all_items if h["sentiment"] == "Risk Alert")
    positives = sum(1 for h in all_items if h["sentiment"] == "Positive")
    neutrals = len(all_items) - alerts - positives

    return {
        "news_risk_adjustment": int(adj),
        "risk_alert_count": int(alerts),
        "positive_count": int(positives),
        "neutral_count": int(neutrals),
        "source_status": source_status,
        "fetched_at_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "direct_headlines": direct_clean,
        "indirect_headlines": indirect_only,
    }
