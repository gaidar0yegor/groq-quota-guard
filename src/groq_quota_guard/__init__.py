"""groq-quota-guard: token-budget pacing for rate-limited LLM APIs.

Born from a real stall: Groq free tier (gpt-oss-120b) allows 1000
requests/day but only 200K tokens/day and 8K tokens/min. The token cap
binds, not requests. Worse, after a daily-limit 429 our code slept until
UTC midnight without rechecking — while quota had actually recovered
hours earlier. This library paces by tokens, classifies 429s, and probes
with capped sleep instead of trusting the calendar.
"""
from .guard import (
    DailyLimitError,
    GuardConfig,
    QuotaGuard,
    RateLimitError,
    RateLimitKind,
    Usage,
    classify_rate_limit,
    guarded,
)

__all__ = [
    "DailyLimitError",
    "GuardConfig",
    "QuotaGuard",
    "RateLimitError",
    "RateLimitKind",
    "Usage",
    "classify_rate_limit",
    "guarded",
]
__version__ = "0.1.0"
