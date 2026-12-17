"""Optional Redis distributed LockPort adapter (`pip install ontofly[redis]`).

No `redis` package is imported at module import time; it is lazy-imported when connecting
if an external client is not injected.
"""

from __future__ import annotations

import time
import uuid
from contextlib import contextmanager
from typing import Any, Iterator

_RELEASE_LUA = """
if redis.call("get", KEYS[1]) == ARGV[1] then
    return redis.call("del", KEYS[1])
else
    return 0
end
"""


class RedisLockAdapter:
    """Distributed LockPort backed by Redis atomic NX PX + token-safe Lua release."""

    def __init__(
        self,
        client: Any = None,
        url: str | None = None,
        key_prefix: str = "ontofly:lock:",
        ttl_ms: int = 15000,
        poll_interval: float = 0.05,
    ) -> None:
        self._client = client
        self._url = url or "redis://localhost:6379/0"
        self.key_prefix = key_prefix
        self.ttl_ms = int(ttl_ms)
        self.poll_interval = float(poll_interval)

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        try:
            import redis  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "RedisLockAdapter requires the 'redis' extra: pip install ontofly[redis]"
            ) from exc
        self._client = redis.Redis.from_url(self._url)
        return self._client

    def _release(self, client: Any, full_key: str, token: str) -> None:
        if hasattr(client, "eval"):
            client.eval(_RELEASE_LUA, 1, full_key, token)
            return
        # Safe fallback for duck-typed mock clients without Lua eval
        cur = client.get(full_key)
        if isinstance(cur, bytes):
            cur = cur.decode("utf-8", errors="ignore")
        if cur == token:
            client.delete(full_key)

    @contextmanager
    def acquire(self, key: str, timeout: float = 10.0) -> Iterator[None]:
        client = self._get_client()
        full_key = f"{self.key_prefix}{key}"
        token = uuid.uuid4().hex
        deadline = time.monotonic() + float(timeout)

        acquired = False
        while True:
            if client.set(full_key, token, nx=True, px=self.ttl_ms):
                acquired = True
                break
            if time.monotonic() >= deadline:
                break
            time.sleep(self.poll_interval)

        if not acquired:
            raise TimeoutError(f"Failed to acquire Redis lock for '{full_key}' within {timeout}s")

        try:
            yield
        finally:
            self._release(client, full_key, token)
