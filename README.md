# groq-quota-guard

Token-budget pacing and classified 429 retries for rate-limited LLM APIs.
Stdlib only, zero dependencies. Groq free tier first, any
OpenAI-compatible endpoint works.

## The stall this came from

A distillation pilot used Groq's free tier with `openai/gpt-oss-120b` as
teacher. The advertised limit reads fine: **1000 requests/day**. The
binding limits are the other two: **200K tokens/day** and **8K
tokens/min**. One arm of the pilot burned 201,748 tokens in 250 calls in
a day — request count never mattered.

Worse: after a daily-limit 429, the retry code slept **until UTC
midnight** (1439 minutes) without rechecking. Quota had actually
recovered hours earlier; a tiny probe call returned HTTP 200 while the
pilot was still asleep. The fix was one line — cap the sleep at 30
minutes and probe — but the pacing and classification around it deserve
to be a library, not a patch.

## What it does

1. **Paces by tokens, not requests.** Sliding 60-second window against
   the per-minute token cap, with a safety margin (default 87.5%:
   7000 of 8000 TPM).
2. **Classifies 429s.** Per-minute vs daily, from the error body and
   `Retry-After` header. Daily hints win — daily 429 bodies often also
   mention minute limits.
3. **Probes daily limits.** Capped sleep (default max 30 min) instead of
   sleeping to midnight. Quota windows recover earlier than the calendar
   says; check, don't trust.
4. **Tracks usage** from response `usage` fields: calls, total tokens,
   429 count.

## Quickstart

```python
from groq_quota_guard import QuotaGuard

guard = QuotaGuard()  # Groq free-tier defaults: 8K TPM, 200K TPD
resp = guard.chat_completion(
    base_url="https://api.groq.com/openai/v1",
    api_key="...",  # your key, from your env — never hardcode
    model="openai/gpt-oss-120b",
    messages=[{"role": "user", "content": "2+2?"}],
    estimated_tokens=1000,
)
print(resp["choices"][0]["message"]["content"])
print(guard.total_usage.total_tokens, "tokens,", guard.calls, "calls")
```

Already have a client? Wrap any callable returning `(result, Usage)` or
a dict with a `usage` field:

```python
from groq_quota_guard import QuotaGuard, guarded

guard = QuotaGuard()

@guarded(guard, estimated_tokens=1200)
def call_teacher(prompt):
    return my_client.chat(prompt)  # dict with "usage"
```

Raise `RateLimitError` from your callable on 429 (see
`classify_rate_limit`) and the guard handles pacing, per-minute retries,
and daily probing.

## Honest limits

- Pacing is per-process. Two processes sharing one API key (our pilot
  shared its key with another agent) will still collide — the guard
  reduces 429s, it cannot see the other process.
- Token estimates are yours to supply; actual usage is recorded after
  each call and corrects the window.
- Daily probing trades a few wasted requests for not sleeping through
  recovered quota. At 30-minute probes that's at most 48 requests/day.

## Tests

```bash
python -m unittest discover -s tests -v
```

Mock transport, fake clock, no network, no API keys.

## License

MIT — Yegor Gaidar, Lobster Swamp.
