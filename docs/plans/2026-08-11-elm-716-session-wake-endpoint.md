# ELM-716 — MVP native exact-session wake endpoint

## Outcome
Add an authenticated Hermes-native `POST /api/sessions/{session_id}/wake` that
resolves the **exact** stored session to its original live messaging adapter, runs one
assistant turn on caller-supplied wake text, and **pushes the reply through that
original adapter** (Telegram/Discord) — not just back over HTTP. Fail-closed: when the
exact session/profile/route cannot be proven, reject with no fallback recipient.

This is a **proof before hardening**. The live PKA feedback bus remains the durable
retry / dedup / dead-letter owner; this endpoint adds only process-local mutual
exclusion + idempotency.

## Pattern reused (proven in tree)
The handoff watcher (`gateway/run.py:8215-8260`) is the only existing production code
that does "run one turn + push reply through a specific adapter". We mirror it exactly:
`MessageEvent(text, source, internal=True)` → `runner._handle_message(event)` →
`adapter.send(chat_id, content, metadata={"thread_id": ...})`.

`APIServerAdapter.gateway_runner` (set by the runner for every adapter at
`run.py:9690/9743/9752`) is the handle the endpoint uses to reach the runner and the
live adapter registry.

## Affected files (surgical)
1. `gateway/platforms/api_server.py`
   - route row `("POST", "/api/sessions/{session_id}/wake", self._handle_session_wake)`
   - `_handle_capabilities`: add `endpoints.session_wake` + `features.session_wake`
   - adapter init: `self._wake_session_inflight: set[str]`, `self._wake_results: OrderedDict`
   - `_handle_session_wake` + helpers `_resolve_wake_target`, wake idempotency store/lookup
2. `tests/gateway/test_session_wake.py` (new) — the 8 focused tests

## Non-goals (documented in code + comment to reviewer)
No new service/queue/db/webhook/profile-change/installed-gateway mutation/restart/live
send/upstream PR. No durable retry or cross-process dedup (PKA bus owns that).
Idempotency is **process-local**, keyed by `(session_id, event_id)`, TTL+LRU bounded.
A truly-simultaneous identical event returns retryable `session_busy` (caller retries →
stored result); the tested duplicate case is the sequential retry, which returns the
prior accepted result.

## Resolution / fail-closed matrix (criterion 2)
`row = db.get_session(session_id)` then:
- missing → `session_not_found` (404)
- `ended_at` set → `session_ended` (409)
- no `origin_json` (unbound) → `session_unbound` (409)
- `origin_json` unparseable → `session_unbound` (409)
- platform in `{LOCAL, API_SERVER, WEBHOOK, MSGRAPH_WEBHOOK}` → `api_only_session` /
  `non_push_platform` (409)  — covers the "API-only session rejected" test
- `gateway_runner` absent → `runner_unavailable` (503)
- adapter not in `runner.adapters` → `adapter_unavailable` (409)
- session profile clearly mismatches the gateway's served profile → `wrong_profile` (409)
Otherwise: exact target proven → run + push.

## Mutual exclusion + idempotency
- `_wake_session_inflight` (set of session_id): non-blocking per-session mutex for wake
  requests. Busy → `session_busy` (409, retryable). Single event loop → membership is
  atomic; satisfies "fail with a clear retryable response rather than racing".
- `_wake_results` (OrderedDict `(session_id, event_id) -> receipt`, TTL 300s / max 1000):
  sequential duplicate returns prior receipt with `outcome="duplicate"`; the agent turn
  + `adapter.send` run exactly once.

## Receipt (criterion 7 — no credentials / raw routing index leaked)
`{object, session_id (caller-provided), event_id, outcome ∈ {delivered,rejected,duplicate},
reason?, retryable?, delivered, platform}`. `chat_id`/`thread_id`/`session_key`/tokens are
never echoed.

## Test mapping (criterion 8)
1 auth required · 2 exact Telegram delivery (asserts `adapter.send` chat_id+thread_id) ·
3 wrong/missing route rejected · 4 API-only session rejected · 5 duplicate runs/sends once ·
6 concurrent wake deferred/rejected · 7 capability advertisement · 8 existing
`tests/gateway/test_session_api.py` stays green. (`gateway/wake.py` does not exist in this
fork; there are no wake.py tests to regress.)

## Landing gate
Commit on `agent/claude-glm-miki/02459316`, push, prove reachability via `git ls-remote`,
post fresh pytest evidence, hand to Reviewer Agy Gemini — Miki.
