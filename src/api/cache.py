"""Redis caching and per-IP sliding-window rate limiter with in-memory TTL fallback."""
from __future__ import annotations

import json
import logging
import threading
import time
import uuid
from collections import OrderedDict, defaultdict, deque
from typing import Any

import redis

from src.config import CACHE_TTL_SECONDS, RATE_LIMIT_PER_MIN, REDIS_URL

logger = logging.getLogger(__name__)


class CacheAndRateLimiter:
    """Provides 15-minute bounded LRU TTL caching and sliding-window rate limiting."""

    def __init__(
        self,
        redis_url: str = REDIS_URL,
        ttl_seconds: int = CACHE_TTL_SECONDS,
        rate_limit_per_min: int = RATE_LIMIT_PER_MIN,
        maxsize: int = 512,
    ) -> None:
        self.ttl_seconds = ttl_seconds
        self.rate_limit_per_min = rate_limit_per_min
        self.maxsize = max(1, int(maxsize))
        self._lock = threading.Lock()
        self._mem_cache: OrderedDict[str, tuple[float, str]] = OrderedDict()
        self._mem_rate: dict[str, deque[float]] = defaultdict(deque)
        self._redis: redis.Redis | None = None
        self._connect_redis(redis_url)

    def _connect_redis(self, redis_url: str) -> None:
        try:
            client = redis.Redis.from_url(
                redis_url,
                decode_responses=True,
                socket_connect_timeout=0.5,
                socket_timeout=0.5,
            )
            client.ping()
            self._redis = client
        except Exception as exc:
            logger.warning("Redis unavailable; falling back to in-memory cache (%s)", exc)
            self._redis = None

    @property
    def backend_name(self) -> str:
        return "redis" if self._redis is not None else "in-memory-fallback"

    def get_json(self, key: str) -> tuple[dict[str, Any] | None, str]:
        """Retrieve cached JSON payload and return (data, 'HIT'|'MISS')."""
        if self._redis is not None:
            try:
                raw = self._redis.get(key)
                if raw is not None:
                    return json.loads(raw), "HIT"
                return None, "MISS"
            except Exception as exc:
                logger.warning("Redis get_json failed; switching to in-memory fallback (%s)", exc)
                self._redis = None

        now = time.monotonic()
        with self._lock:
            entry = self._mem_cache.get(key)
            if entry is not None:
                expires_at, raw = entry
                if now < expires_at:
                    self._mem_cache.move_to_end(key)
                    return json.loads(raw), "HIT"
                del self._mem_cache[key]
        return None, "MISS"

    def set_json(self, key: str, value: dict[str, Any], ttl_seconds: int | None = None) -> None:
        """Store JSON payload with TTL and bounded LRU eviction."""
        ttl = ttl_seconds if ttl_seconds is not None else self.ttl_seconds
        raw = json.dumps(value)
        if self._redis is not None:
            try:
                self._redis.setex(key, ttl, raw)
                return
            except Exception as exc:
                logger.warning("Redis set_json failed; switching to in-memory fallback (%s)", exc)
                self._redis = None

        with self._lock:
            self._mem_cache[key] = (time.monotonic() + ttl, raw)
            self._mem_cache.move_to_end(key)
            while len(self._mem_cache) > self.maxsize:
                self._mem_cache.popitem(last=False)

    def check_rate_limit(self, client_ip: str) -> bool:
        """Return True if request is within sliding 60s window, False if rate-limited."""
        now = time.time()
        window_start = now - 60.0
        if self._redis is not None:
            try:
                rkey = f"ratelimit:{client_ip}"
                pipe = self._redis.pipeline()
                pipe.zremrangebyscore(rkey, 0, window_start)
                pipe.zcard(rkey)
                _, count = pipe.execute()
                if int(count) >= self.rate_limit_per_min:
                    return False
                member = f"{now:.6f}:{uuid.uuid4().hex[:8]}"
                pipe2 = self._redis.pipeline()
                pipe2.zadd(rkey, {member: now})
                pipe2.expire(rkey, 65)
                pipe2.execute()
                return True
            except Exception as exc:
                logger.warning("Redis rate_limit failed; switching to in-memory fallback (%s)", exc)
                self._redis = None

        with self._lock:
            if len(self._mem_rate) > 1024:
                stale_ips = [
                    ip
                    for ip, q in self._mem_rate.items()
                    if not q or q[-1] < window_start
                ]
                for ip in stale_ips:
                    del self._mem_rate[ip]
            dq = self._mem_rate[client_ip]
            while dq and dq[0] < window_start:
                dq.popleft()
            if len(dq) >= self.rate_limit_per_min:
                return False
            dq.append(now)
            return True

    def invalidate_prefix(self, prefix: str) -> int:
        """Invalidate all cached keys starting with prefix."""
        count = 0
        if self._redis is not None:
            try:
                keys = list(self._redis.scan_iter(match=f"{prefix}*"))
                if keys:
                    count += int(self._redis.delete(*keys))
            except Exception as exc:
                logger.warning("Redis invalidate_prefix failed; switching to in-memory fallback (%s)", exc)
                self._redis = None

        with self._lock:
            to_del = [k for k in self._mem_cache if k.startswith(prefix)]
            for k in to_del:
                del self._mem_cache[k]
                count += 1
        return count

    def purge_expired(self) -> int:
        """Remove expired entries from in-memory cache and return count removed."""
        now = time.monotonic()
        removed = 0
        with self._lock:
            expired = [k for k, (exp, _) in self._mem_cache.items() if now >= exp]
            for k in expired:
                del self._mem_cache[k]
                removed += 1
        return removed
