"""Core pacing, 429 classification, and retry logic. Stdlib only."""
from __future__ import annotations

import functools
import json
import time
import urllib.error
import urllib.request
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Deque, Mapping, Optional, Tuple


class RateLimitKind(Enum):
    PER_MINUTE = "per_minute"
    DAILY = "daily"
    UNKNOWN = "unknown"


class RateLimitError(Exception):
    def __init__(self, kind: RateLimitKind, body: str = "",
                 retry_after: Optional[float] = None):
        super().__init__(f"rate limited ({kind.value}): {body[:200]}")
        self.kind = kind
        self.body = body
        self.retry_after = retry_after


class DailyLimitError(RateLimitError):
    """Raised when daily-limit retries are exhausted."""


@dataclass
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    @classmethod
    def from_response(cls, data: Mapping[str, Any]) -> "Usage":
        u = data.get("usage") or {}
        return cls(
            prompt_tokens=int(u.get("prompt_tokens", 0) or 0),
            completion_tokens=int(u.get("completion_tokens", 0) or 0),
        )


@dataclass
class GuardConfig:
    # Groq free tier gpt-oss-120b defaults; override per provider/model.
    tokens_per_minute: int = 8_000
    tokens_per_day: Optional[int] = 200_000
    safety_margin: float = 0.875      # pace at 87.5% of the minute cap
    daily_probe_cap_seconds: float = 1800.0   # never sleep >30 min blind
    per_minute_max_wait: float = 120.0
    max_daily_probes: int = 48        # ~24h of 30-min probes, then give up
    max_per_minute_retries: int = 10

    @property
    def effective_tpm(self) -> float:
        return self.tokens_per_minute * self.safety_margin


_DAILY_HINTS = ("per day", "daily", "tokens per day", "tpd", "rpd",
                "requests per day", "day limit")
_MINUTE_HINTS = ("per minute", "tpm", "rpm", "minute limit")


def classify_rate_limit(body: str,
                        headers: Optional[Mapping[str, str]] = None
                        ) -> Tuple[RateLimitKind, Optional[float]]:
    """Classify a 429 from its body/headers. Returns (kind, retry_after)."""
    text = (body or "").lower()
    retry_after: Optional[float] = None
    if headers:
        raw = headers.get("retry-after") or headers.get("Retry-After")
        if raw is not None:
            try:
                retry_after = float(raw)
            except (TypeError, ValueError):
                retry_after = None
    # Daily hints win: a daily 429 body often also mentions minute limits.
    if any(h in text for h in _DAILY_HINTS):
        return RateLimitKind.DAILY, retry_after
    if any(h in text for h in _MINUTE_HINTS):
        return RateLimitKind.PER_MINUTE, retry_after
    # A retry-after far beyond a minute implies a daily window.
    if retry_after is not None and retry_after > 300:
        return RateLimitKind.DAILY, retry_after
    return RateLimitKind.UNKNOWN, retry_after


class QuotaGuard:
    """Token-budget pacing + classified 429 retries.

    time_fn/sleep_fn are injectable for tests.
    """

    def __init__(self, config: Optional[GuardConfig] = None,
                 time_fn: Callable[[], float] = time.monotonic,
                 sleep_fn: Callable[[float], None] = time.sleep):
        self.config = config or GuardConfig()
        self._time = time_fn
        self._sleep = sleep_fn
        self._window: Deque[Tuple[float, int]] = deque()  # (ts, tokens)
        self.total_usage = Usage()
        self.calls = 0
        self.rate_limited = 0

    # -- pacing ---------------------------------------------------------
    def _prune(self, now: float) -> None:
        while self._window and now - self._window[0][0] >= 60.0:
            self._window.popleft()

    def window_tokens(self) -> int:
        self._prune(self._time())
        return sum(t for _, t in self._window)

    def wait_for_budget(self, estimated_tokens: int) -> float:
        """Sleep until estimated_tokens fit the per-minute budget.

        Returns seconds slept. A single call larger than the whole budget
        is allowed through after the window drains (never deadlock).
        """
        slept = 0.0
        while True:
            now = self._time()
            self._prune(now)
            used = sum(t for _, t in self._window)
            if used == 0 or used + estimated_tokens <= self.config.effective_tpm:
                return slept
            oldest_ts = self._window[0][0]
            wait = max(0.05, 60.0 - (now - oldest_ts))
            wait = min(wait, self.config.per_minute_max_wait)
            self._sleep(wait)
            slept += wait

    def record(self, usage: Usage) -> None:
        self._window.append((self._time(), usage.total_tokens))
        self.total_usage.prompt_tokens += usage.prompt_tokens
        self.total_usage.completion_tokens += usage.completion_tokens
        self.calls += 1

    # -- execution ------------------------------------------------------
    def run(self, fn: Callable[[], Tuple[Any, Usage]],
            estimated_tokens: int = 1000) -> Any:
        """Run fn() -> (result, usage) with pacing and 429 handling.

        fn raises RateLimitError on 429. Per-minute limits retry after
        retry-after (capped); daily limits probe with capped sleep
        (max daily_probe_cap_seconds) instead of sleeping to midnight.
        """
        daily_probes = 0
        minute_retries = 0
        while True:
            self.wait_for_budget(estimated_tokens)
            try:
                result, usage = fn()
            except RateLimitError as exc:
                self.rate_limited += 1
                if exc.kind is RateLimitKind.DAILY:
                    daily_probes += 1
                    if daily_probes > self.config.max_daily_probes:
                        raise DailyLimitError(exc.kind, exc.body,
                                              exc.retry_after) from exc
                    wait = self.config.daily_probe_cap_seconds
                    if exc.retry_after is not None:
                        wait = min(wait, max(1.0, exc.retry_after))
                    self._sleep(wait)
                    continue
                minute_retries += 1
                if minute_retries > self.config.max_per_minute_retries:
                    raise
                wait = exc.retry_after if exc.retry_after is not None else 5.0
                self._sleep(min(max(0.05, wait),
                                self.config.per_minute_max_wait))
                continue
            self.record(usage)
            return result

    # -- OpenAI-compatible chat completions (stdlib urllib) -------------
    def chat_completion(self, *, base_url: str, api_key: str, model: str,
                        messages: list, estimated_tokens: int = 1000,
                        transport: Optional[Callable] = None,
                        **extra: Any) -> dict:
        """POST {base_url}/chat/completions with pacing/retries.

        transport(url, payload_dict, headers) -> (status, headers, body_str)
        is injectable for tests; default uses urllib.
        """
        url = base_url.rstrip("/") + "/chat/completions"
        payload = {"model": model, "messages": messages, **extra}
        headers = {"Authorization": f"Bearer {api_key}",
                   "Content-Type": "application/json"}
        send = transport or _urllib_transport

        def attempt() -> Tuple[dict, Usage]:
            status, resp_headers, body = send(url, payload, headers)
            if status == 429:
                kind, retry_after = classify_rate_limit(body, resp_headers)
                raise RateLimitError(kind, body, retry_after)
            if status >= 400:
                raise RuntimeError(f"HTTP {status}: {body[:300]}")
            data = json.loads(body)
            return data, Usage.from_response(data)

        return self.run(attempt, estimated_tokens=estimated_tokens)


def _urllib_transport(url: str, payload: dict, headers: dict):
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode(), headers=headers,
        method="POST")
    try:
        with urllib.request.urlopen(req) as resp:
            return resp.status, dict(resp.headers), resp.read().decode()
    except urllib.error.HTTPError as exc:
        return exc.code, dict(exc.headers or {}), exc.read().decode(
            errors="replace")


def guarded(guard: QuotaGuard, estimated_tokens: int = 1000):
    """Decorator: wrap any callable returning (result, Usage) or a dict
    with a 'usage' field."""
    def deco(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            def attempt():
                out = fn(*args, **kwargs)
                if isinstance(out, tuple) and len(out) == 2:
                    return out
                if isinstance(out, Mapping):
                    return out, Usage.from_response(out)
                return out, Usage()
            return guard.run(attempt, estimated_tokens=estimated_tokens)
        return wrapper
    return deco
