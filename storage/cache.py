import json
import pickle
from typing import Any, Optional

from app.core.constants import CACHE_PREFIX
from app.core.logger import get_logger

logger = get_logger(__name__)


class Cache:
    """
    Redis cache wrapper with JSON + pickle serialization.

    Features:
      - Enabled/disabled flag (graceful no-op when disabled)
      - JSON for simple dicts/lists (human-readable in Redis)
      - Pickle fallback for complex objects (numpy arrays, DataFrames)
      - Pattern-based key flushing
      - Ping health check
      - TTL support per key
    """

    def __init__(
        self,
        url:         str  = "redis://localhost:6379/0",
        enabled:     bool = True,
        default_ttl: int  = 300,
    ):
        self.url         = url
        self.enabled     = enabled
        self.default_ttl = default_ttl
        self._client     = None

        if self.enabled:
            self._connect()

    # ─── Connection ───────────────────────────────────────────────────────────

    def _connect(self) -> None:
        try:
            import redis
            self._client = redis.Redis.from_url(
                self.url,
                decode_responses=False,    # raw bytes — we handle decoding
                socket_connect_timeout=5,
                socket_timeout=5,
                retry_on_timeout=True,
            )
            self._client.ping()
            logger.info(f"Cache connected -> {self._safe_url()}")
        except Exception as e:
            logger.warning(
                f"Cache connection failed -> {e}. "
                f"Running without cache."
            )
            self.enabled = False
            self._client = None

    def ping(self) -> bool:
        """Health check — raises if cache unreachable."""
        if not self.enabled or not self._client:
            raise ConnectionError("Cache is disabled or not connected")
        try:
            self._client.ping()
            return True
        except Exception as e:
            raise ConnectionError(f"Cache ping failed: {e}")

    # ─── Core Operations ──────────────────────────────────────────────────────

    def get(self, key: str) -> Optional[Any]:
        """
        Get value from cache.
        Returns None if key missing, cache disabled, or error.
        """
        if not self._is_available():
            return None

        full_key = self._make_key(key)
        try:
            raw = self._client.get(full_key)
            if raw is None:
                return None

            value = self._deserialize(raw)
            logger.debug(f"Cache GET -> {full_key}")
            return value

        except Exception as e:
            logger.warning(f"Cache GET failed for {full_key}: {e}")
            return None

    def set(
        self,
        key:   str,
        value: Any,
        ttl:   Optional[int] = None,
    ) -> bool:
        """
        Set key-value in cache with TTL.
        Returns True on success, False on failure.
        """
        if not self._is_available():
            return False

        full_key = self._make_key(key)
        ttl      = ttl if ttl is not None else self.default_ttl

        try:
            raw = self._serialize(value)
            self._client.setex(full_key, ttl, raw)
            logger.debug(f"Cache SET -> {full_key} ttl={ttl}s")
            return True

        except Exception as e:
            logger.warning(f"Cache SET failed for {full_key}: {e}")
            return False

    def delete(self, key: str) -> bool:
        """Delete a single key from cache."""
        if not self._is_available():
            return False

        full_key = self._make_key(key)
        try:
            deleted = self._client.delete(full_key)
            logger.debug(f"Cache DELETE -> {full_key} deleted={deleted}")
            return bool(deleted)
        except Exception as e:
            logger.warning(f"Cache DELETE failed for {full_key}: {e}")
            return False

    def exists(self, key: str) -> bool:
        """Check if a key exists in cache."""
        if not self._is_available():
            return False
        try:
            return bool(self._client.exists(self._make_key(key)))
        except Exception:
            return False

    def ttl(self, key: str) -> int:
        """Returns remaining TTL in seconds. -1 = no TTL, -2 = not found."""
        if not self._is_available():
            return -2
        try:
            return self._client.ttl(self._make_key(key))
        except Exception:
            return -2

    def increment(self, key: str, amount: int = 1) -> Optional[int]:
        """Atomic increment — useful for rate limiting counters."""
        if not self._is_available():
            return None
        try:
            return self._client.incr(self._make_key(key), amount)
        except Exception as e:
            logger.warning(f"Cache INCREMENT failed for {key}: {e}")
            return None

    # ─── Bulk Operations ──────────────────────────────────────────────────────

    def flush_all(self) -> int:
        """
        Flush ALL keys under the market_predictor: prefix.
        Returns number of keys deleted.
        """
        if not self._is_available():
            return 0

        try:
            pattern = f"{CACHE_PREFIX}*"
            keys    = self._client.keys(pattern)
            if not keys:
                return 0
            deleted = self._client.delete(*keys)
            logger.info(f"Cache flush_all -> deleted {deleted} keys")
            return deleted
        except Exception as e:
            logger.warning(f"Cache flush_all failed: {e}")
            return 0

    def flush_pattern(self, pattern: str) -> int:
        """
        Delete all keys matching a pattern.
        e.g. flush_pattern("*AAPL*") clears all AAPL predictions.
        Returns number of keys deleted.
        """
        if not self._is_available():
            return 0

        try:
            full_pattern = f"{CACHE_PREFIX}{pattern}"
            keys         = self._client.keys(full_pattern)
            if not keys:
                return 0
            deleted = self._client.delete(*keys)
            logger.info(f"Cache flush_pattern({pattern}) -> deleted {deleted} keys")
            return deleted
        except Exception as e:
            logger.warning(f"Cache flush_pattern failed: {e}")
            return 0

    def get_all_keys(self) -> list[str]:
        """Returns all cache keys under market_predictor: prefix."""
        if not self._is_available():
            return []
        try:
            pattern = f"{CACHE_PREFIX}*"
            keys    = self._client.keys(pattern)
            return [k.decode("utf-8") for k in keys]
        except Exception:
            return []

    def get_stats(self) -> dict:
        """Returns Redis memory + key stats."""
        if not self._is_available():
            return {"enabled": False}

        try:
            info      = self._client.info("memory")
            key_count = len(self.get_all_keys())
            return {
                "enabled":          True,
                "connected":        True,
                "key_count":        key_count,
                "used_memory_mb":   round(info.get("used_memory", 0) / 1024 / 1024, 2),
                "peak_memory_mb":   round(info.get("used_memory_peak", 0) / 1024 / 1024, 2),
                "default_ttl":      self.default_ttl,
            }
        except Exception as e:
            return {"enabled": True, "connected": False, "error": str(e)}

    # ─── Serialization ────────────────────────────────────────────────────────

    def _serialize(self, value: Any) -> bytes:
        """
        Try JSON first (readable in Redis CLI).
        Fall back to pickle for complex types.
        """
        try:
            return b"json:" + json.dumps(value).encode("utf-8")
        except (TypeError, ValueError):
            return b"pkl:" + pickle.dumps(value)

    def _deserialize(self, raw: bytes) -> Any:
        """Detect serialization format and decode accordingly."""
        if raw.startswith(b"json:"):
            return json.loads(raw[5:].decode("utf-8"))
        elif raw.startswith(b"pkl:"):
            return pickle.loads(raw[4:])
        else:
            # Legacy fallback — try JSON then pickle
            try:
                return json.loads(raw.decode("utf-8"))
            except Exception:
                return pickle.loads(raw)

    # ─── Helpers ──────────────────────────────────────────────────────────────

    def _make_key(self, key: str) -> str:
        """Prefix all keys with CACHE_PREFIX to namespace them."""
        if key.startswith(CACHE_PREFIX):
            return key
        return f"{CACHE_PREFIX}{key}"

    def _is_available(self) -> bool:
        return self.enabled and self._client is not None

    def _safe_url(self) -> str:
        """Mask password in Redis URL for logging."""
        try:
            from urllib.parse import urlparse, urlunparse
            parsed = urlparse(self.url)
            if parsed.password:
                masked = parsed._replace(
                    netloc=parsed.netloc.replace(parsed.password, "***")
                )
                return urlunparse(masked)
            return self.url
        except Exception:
            return "redis://***"

    def __repr__(self) -> str:
        return (
            f"Cache("
            f"enabled={self.enabled}, "
            f"url={self._safe_url()}, "
            f"ttl={self.default_ttl}s)"
        )
