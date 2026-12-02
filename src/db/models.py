"""SQLAlchemy ORM models for predictions and drift events."""
from __future__ import annotations

from datetime import UTC, datetime

from sqlalchemy import DateTime, Float, Integer, String
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


def _utc_now() -> datetime:
    return datetime.now(UTC)


class Base(DeclarativeBase):
    """Base ORM class."""


class PredictionLog(Base):
    __tablename__ = "prediction_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    ticker: Mapped[str] = mapped_column(String(16), index=True)
    market: Mapped[str] = mapped_column(String(32))
    lam: Mapped[float] = mapped_column(Float)
    predicted_return: Mapped[float] = mapped_column(Float)
    signal: Mapped[str] = mapped_column(String(64))
    volatility_14d: Mapped[float] = mapped_column(Float)
    drift_status: Mapped[str] = mapped_column(String(32))
    cache_status: Mapped[str] = mapped_column(String(16))
    latency_ms: Mapped[float] = mapped_column(Float)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now)


class DriftEvent(Base):
    __tablename__ = "drift_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    market: Mapped[str] = mapped_column(String(32), index=True)
    status: Mapped[str] = mapped_column(String(32))
    ks_stat: Mapped[float] = mapped_column(Float)
    ks_p_value: Mapped[float] = mapped_column(Float)
    wasserstein_distance: Mapped[float] = mapped_column(Float)
    normalized_drift_score: Mapped[float] = mapped_column(Float)
    window_days: Mapped[int] = mapped_column(Integer)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now)
