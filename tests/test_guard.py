import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from groq_quota_guard import (  # noqa: E402
    DailyLimitError, GuardConfig, QuotaGuard, RateLimitError,
    RateLimitKind, Usage, classify_rate_limit, guarded,
)


class FakeClock:
    def __init__(self):
        self.now = 0.0
        self.sleeps = []

    def time(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds


def make_guard(clock, **cfg):
    return QuotaGuard(GuardConfig(**cfg), time_fn=clock.time,
                      sleep_fn=clock.sleep)


class ClassifyTests(unittest.TestCase):
    def test_daily_body(self):
        kind, _ = classify_rate_limit(
            "Rate limit reached: tokens per day (TPD) exceeded")
        self.assertIs(kind, RateLimitKind.DAILY)

    def test_minute_body(self):
        kind, ra = classify_rate_limit(
            "tokens per minute (TPM) exceeded", {"retry-after": "7"})
        self.assertIs(kind, RateLimitKind.PER_MINUTE)
        self.assertEqual(ra, 7.0)

    def test_daily_wins_over_minute_mention(self):
        kind, _ = classify_rate_limit(
            "daily limit; per minute limit is 8000")
        self.assertIs(kind, RateLimitKind.DAILY)

    def test_long_retry_after_implies_daily(self):
        kind, _ = classify_rate_limit("slow down", {"Retry-After": "3600"})
        self.assertIs(kind, RateLimitKind.DAILY)

    def test_unknown(self):
        kind, ra = classify_rate_limit("nope")
        self.assertIs(kind, RateLimitKind.UNKNOWN)
        self.assertIsNone(ra)


class PacingTests(unittest.TestCase):
    def test_waits_when_window_full(self):
        clock = FakeClock()
        guard = make_guard(clock, tokens_per_minute=8000)
        guard.record(Usage(prompt_tokens=6000, completion_tokens=1000))
        guard.wait_for_budget(1000)  # 7000+1000 > 7000 effective
        self.assertTrue(clock.sleeps)
        self.assertEqual(guard.window_tokens(), 0)

    def test_no_wait_within_budget(self):
        clock = FakeClock()
        guard = make_guard(clock, tokens_per_minute=8000)
        guard.record(Usage(prompt_tokens=1000))
        self.assertEqual(guard.wait_for_budget(1000), 0.0)
        self.assertEqual(clock.sleeps, [])

    def test_oversized_call_never_deadlocks(self):
        clock = FakeClock()
        guard = make_guard(clock, tokens_per_minute=8000)
        self.assertEqual(guard.wait_for_budget(999_999), 0.0)


class RunTests(unittest.TestCase):
    def test_daily_limit_probes_with_capped_sleep(self):
        clock = FakeClock()
        guard = make_guard(clock)
        attempts = {"n": 0}

        def fn():
            attempts["n"] += 1
            if attempts["n"] < 3:
                raise RateLimitError(RateLimitKind.DAILY, "TPD",
                                     retry_after=40_000)  # to midnight
            return "ok", Usage(prompt_tokens=10, completion_tokens=5)

        self.assertEqual(guard.run(fn), "ok")
        # Never slept to midnight: each probe capped at 1800s.
        self.assertEqual(clock.sleeps, [1800.0, 1800.0])
        self.assertEqual(guard.total_usage.total_tokens, 15)
        self.assertEqual(guard.rate_limited, 2)

    def test_daily_limit_gives_up(self):
        clock = FakeClock()
        guard = make_guard(clock, max_daily_probes=2)

        def fn():
            raise RateLimitError(RateLimitKind.DAILY, "TPD")

        with self.assertRaises(DailyLimitError):
            guard.run(fn)

    def test_per_minute_retry_after(self):
        clock = FakeClock()
        guard = make_guard(clock)
        attempts = {"n": 0}

        def fn():
            attempts["n"] += 1
            if attempts["n"] == 1:
                raise RateLimitError(RateLimitKind.PER_MINUTE, "TPM",
                                     retry_after=7)
            return "ok", Usage()

        self.assertEqual(guard.run(fn), "ok")
        self.assertEqual(clock.sleeps, [7.0])


class ChatCompletionTests(unittest.TestCase):
    def test_mock_transport_429_then_success(self):
        clock = FakeClock()
        guard = make_guard(clock)
        calls = []

        def transport(url, payload, headers):
            calls.append((url, payload))
            if len(calls) == 1:
                return 429, {"retry-after": "3"}, "tokens per minute (TPM)"
            body = json.dumps({
                "choices": [{"message": {"content": "hi"}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 50},
            })
            return 200, {}, body

        out = guard.chat_completion(
            base_url="https://api.groq.com/openai/v1", api_key="test",
            model="openai/gpt-oss-120b",
            messages=[{"role": "user", "content": "hi"}],
            transport=transport)
        self.assertEqual(out["choices"][0]["message"]["content"], "hi")
        self.assertEqual(guard.total_usage.total_tokens, 150)
        self.assertTrue(calls[0][0].endswith("/chat/completions"))

    def test_http_error_raises(self):
        clock = FakeClock()
        guard = make_guard(clock)
        with self.assertRaises(RuntimeError):
            guard.chat_completion(
                base_url="https://example.invalid/v1", api_key="t",
                model="m", messages=[],
                transport=lambda u, p, h: (500, {}, "boom"))


class DecoratorTests(unittest.TestCase):
    def test_guarded_dict_usage(self):
        clock = FakeClock()
        guard = make_guard(clock)

        @guarded(guard)
        def call():
            return {"usage": {"prompt_tokens": 3, "completion_tokens": 4}}

        call()
        self.assertEqual(guard.total_usage.total_tokens, 7)
        self.assertEqual(guard.calls, 1)


if __name__ == "__main__":
    unittest.main()
