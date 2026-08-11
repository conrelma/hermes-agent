"""Focused tests for the exact-session wake endpoint (ELM-716), revised on the
installed base (c0106e50e) to close the four controller review findings:

F1 — exact transcript is pinned via ``event.metadata["gateway_session_id"]`` so a
     different currently-active session on the same route is never hijacked.
     Proved at two levels: the HTTP endpoint sets the pin (F1-endpoint), and the
     production ``_handle_message_with_agent`` resolution path honors it against
     a REAL SessionStore with session B current (F1-transcript).
F2 — busy is checked via the canonical ``runner._is_session_running`` BEFORE
     ``_handle_message``; a busy route returns 409 with no run/send and no queue
     mutation.
F3 — an empty/None reply is NOT reported as delivered and is not consumed as an
     idempotency result.
F4 — wrong-profile is rejected in both directions using the canonical
     ``runner._active_profile_name``.
Plus: auth, fail-closed routing, duplicate-runs-once, wake-vs-wake concurrency,
capability advertisement, input validation.
"""

import asyncio
import json
import sys
import threading
import types
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

import gateway.run as gateway_run
from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.platforms.api_server import APIServerAdapter
from gateway.platforms.base import MessageEvent, SendResult
from gateway.session import SessionSource
from hermes_state import SessionDB

AUTH = {"Authorization": "Bearer sk-test"}
SESSION_KEY = "agent:main:telegram:dm:246672479:1294097"


# ---------------------------------------------------------------------------
# Fixtures + helpers
# ---------------------------------------------------------------------------
@pytest.fixture
def session_db(tmp_path):
    db = SessionDB(tmp_path / "state.db")
    try:
        yield db
    finally:
        close = getattr(db, "close", None)
        if callable(close):
            close()


@pytest.fixture
def adapter(session_db):
    adapter = APIServerAdapter(PlatformConfig(enabled=True, extra={"key": "sk-test"}))
    adapter._session_db = session_db
    return adapter


def _wake_app(adapter: APIServerAdapter) -> web.Application:
    app = web.Application()
    app.router.add_get("/v1/capabilities", adapter._handle_capabilities)
    app.router.add_post("/api/sessions/{session_id}/wake", adapter._handle_session_wake)
    return app


def _telegram_source(profile: str = "default") -> SessionSource:
    return SessionSource(
        platform=Platform.TELEGRAM,
        chat_id="246672479",
        chat_type="dm",
        user_id="246672479",
        thread_id="1294097",
        profile=profile,
    )


def _stamp_session(db: SessionDB, session_id: str, source: SessionSource) -> str:
    """Create a stored session whose origin is an exact Telegram DM thread."""
    db.create_session(session_id, "telegram")
    db.record_gateway_session_peer(
        session_id,
        source="telegram",
        session_key=SESSION_KEY,
        chat_id=source.chat_id,
        chat_type=source.chat_type,
        thread_id=source.thread_id,
        origin_json=json.dumps(source.to_dict()),
    )
    return session_id


def _fake_runner(*, handle_message_return="reply to the wake", busy=False,
                 active_profile="default", adapters=None):
    """Minimal stand-in GatewayRunner for HTTP-level endpoint tests.

    Exposes the canonical surface the endpoint calls: ``_handle_message``,
    ``_is_session_running``, ``_session_key_for_source``, ``_active_profile_name``
    and the ``adapters`` registry.
    """
    fake_adapter = SimpleNamespace()
    fake_adapter.send = AsyncMock(return_value=SendResult(success=True))
    runner = SimpleNamespace(
        adapters=adapters if adapters is not None else {Platform.TELEGRAM: fake_adapter},
        _handle_message=AsyncMock(return_value=handle_message_return),
        _is_session_running=MagicMock(return_value=busy),
        _session_key_for_source=MagicMock(return_value=SESSION_KEY),
        _active_profile_name=MagicMock(return_value=active_profile),
    )
    return runner, fake_adapter


# ---------------------------------------------------------------------------
# F1 (endpoint) — the wake pins the exact transcript + internal flag
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_wake_pins_exact_transcript_metadata(adapter, session_db):
    sid = _stamp_session(session_db, "tg-session", _telegram_source())
    runner, _ = _fake_runner()
    captured = {}

    async def _capture(event):
        captured["event"] = event
        return "assistant answer"

    runner._handle_message = AsyncMock(side_effect=_capture)
    adapter.gateway_runner = runner
    app = _wake_app(adapter)
    async with TestClient(TestServer(app)) as cli:
        resp = await cli.post(
            f"/api/sessions/{sid}/wake",
            json={"event_id": "e-pin", "wake_text": "ping"},
            headers=AUTH,
        )
        assert resp.status == 200

    event = captured["event"]
    # F1: the exact requested session_id is pinned so the production resolver
    # runs THIS transcript even if another is currently active on the route.
    assert event.internal is True
    assert event.metadata.get("gateway_session_id") == "tg-session"
    assert event.text == "ping"


# ---------------------------------------------------------------------------
# F1 (transcript) — production resolution honors the pin against a REAL store
# ---------------------------------------------------------------------------
def _real_runner(monkeypatch, tmp_path, db):
    """A REAL GatewayRunner wired to a REAL SessionStore + SessionDB, with only
    the agent execution mocked. Mirrors tests/gateway/test_first_turn_session_meta_rebaseline._bootstrap
    but swaps the MagicMock store for a real one so switch_session actually rebinds."""
    fake_dotenv = types.ModuleType("dotenv")
    fake_dotenv.load_dotenv = lambda *a, **k: None
    monkeypatch.setitem(sys.modules, "dotenv", fake_dotenv)

    config = GatewayConfig()
    runner = gateway_run.GatewayRunner(config)
    runner.adapters = {}
    runner._running_agents = {}
    runner._running_agents_ts = {}
    runner._pending_messages = {}
    runner._pending_approvals = {}
    runner._is_user_authorized = lambda _source: True
    runner._set_session_env = lambda _context: None
    runner._handle_active_session_busy_message = AsyncMock(return_value=False)

    from hermes_state import AsyncSessionDB
    runner._session_db = AsyncSessionDB(db)

    # REAL session store so switch_session / get_or_create_session resolve
    # transcripts exactly as in production (not a MagicMock that discards it).
    from gateway.session import SessionStore, AsyncSessionStore
    store = SessionStore(tmp_path, config)
    store._db = db  # point at the tmp DB (bypass the prod-db guard)
    runner.session_store = store
    runner._async_session_store = AsyncSessionStore(store)

    runner._recover_telegram_topic_thread_id = lambda _source: None
    runner._cache_session_source = lambda _key, _source: None
    runner._is_session_run_current = lambda _key, _gen: True
    runner._begin_session_run_generation = lambda _key: 1
    runner._reply_anchor_for_event = lambda _event: None
    runner._get_guild_id = lambda _event: None
    runner._should_send_voice_reply = lambda *_a, **_kw: False
    runner._is_telegram_topic_lane = lambda _source: False
    runner.hooks = MagicMock()
    runner.hooks.emit = AsyncMock()

    runner._agent_cache = {}
    runner._agent_cache_lock = threading.Lock()

    monkeypatch.setattr(gateway_run, "_hermes_home", tmp_path)
    monkeypatch.setattr(gateway_run, "_resolve_runtime_agent_kwargs", lambda: {"api_key": "fake"})
    monkeypatch.setattr(
        "agent.model_metadata.get_model_context_length",
        lambda *_a, **_k: 100_000,
    )
    return runner


@pytest.mark.asyncio
async def test_wake_pinned_transcript_is_used_not_current(monkeypatch, tmp_path):
    """F1 production proof: two sessions A/B share one Telegram route, B is
    current, the wake pins A — the turn runs in A's transcript, not B's.

    Drives the REAL _handle_message_with_agent against a REAL SessionStore, with
    only the agent execution mocked to record the chosen session_id.
    """
    from hermes_state import SessionDB

    db = SessionDB(db_path=tmp_path / "state.db")
    db.create_session("session-A", source="telegram")
    db.create_session("session-B", source="telegram")

    runner = _real_runner(monkeypatch, tmp_path, db)

    source = _telegram_source()
    entry = await runner.async_session_store.get_or_create_session(source)
    session_key = entry.session_key
    # Make B the currently-active transcript for this route.
    await runner.async_session_store.switch_session(session_key, "session-B")
    assert runner.session_store.peek_session_id(session_key) == "session-B"

    captured: dict = {}

    async def _spy_run_agent(*, session_id, **_kw):
        captured["session_id"] = session_id
        return {
            "final_response": "ok",
            "messages": [
                {"role": "user", "content": "wake"},
                {"role": "assistant", "content": "ok"},
            ],
            "tools": [],
            "history_offset": 0,
            "last_prompt_tokens": 0,
        }

    runner._run_agent = _spy_run_agent

    event = MessageEvent(text="wake payload", source=source, message_id="m1", internal=True)
    event.metadata["gateway_session_id"] = "session-A"  # what the endpoint sets

    await runner._handle_message_with_agent(event, source, session_key, 1)

    # The turn ran in A's transcript even though B was current.
    assert captured.get("session_id") == "session-A"
    # The route is now rebound to A (the user's active route is not silently
    # closed/hijacked to a third session — it points at the requested A).
    assert runner.session_store.peek_session_id(session_key) == "session-A"


# ---------------------------------------------------------------------------
# F2 — busy route (canonical _is_session_running) is rejected without queueing
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_wake_rejects_when_route_busy(adapter, session_db):
    sid = _stamp_session(session_db, "tg-session", _telegram_source())
    # Canonical busy gate reports the route mid-turn.
    runner, fake_adapter = _fake_runner(busy=True)
    adapter.gateway_runner = runner
    app = _wake_app(adapter)
    async with TestClient(TestServer(app)) as cli:
        resp = await cli.post(
            f"/api/sessions/{sid}/wake",
            json={"event_id": "e-busy", "wake_text": "hi"},
            headers=AUTH,
        )
        payload = await resp.json()
    assert resp.status == 409
    assert payload["outcome"] == "rejected"
    assert payload["reason"] == "session_busy"
    assert payload["retryable"] is True
    # No turn ran, no push, no gateway queue mutation.
    runner._handle_message.assert_not_awaited()
    fake_adapter.send.assert_not_awaited()


# ---------------------------------------------------------------------------
# F3 — empty reply is not a delivery and is not consumed as idempotency
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_wake_empty_reply_is_not_delivered(adapter, session_db):
    sid = _stamp_session(session_db, "tg-session", _telegram_source())
    runner, fake_adapter = _fake_runner(handle_message_return="")
    adapter.gateway_runner = runner
    app = _wake_app(adapter)
    async with TestClient(TestServer(app)) as cli:
        resp = await cli.post(
            f"/api/sessions/{sid}/wake",
            json={"event_id": "e-empty", "wake_text": "hi"},
            headers=AUTH,
        )
        payload = await resp.json()
    assert resp.status == 200
    assert payload["outcome"] == "rejected"
    assert payload["reason"] == "no_reply"
    assert payload["delivered"] is False
    fake_adapter.send.assert_not_awaited()
    # Not stored as delivered → a retry with the same event actually re-runs.
    assert ("tg-session", "e-empty") not in adapter._wake_results


# ---------------------------------------------------------------------------
# F4 — wrong-profile rejected in both directions (canonical active profile)
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_wake_rejects_wrong_profile_both_directions(adapter, session_db):
    app = _wake_app(adapter)
    async with TestClient(TestServer(app)) as cli:
        # Direction 1: gateway serves "default", session bound to "other".
        sid_other = _stamp_session(session_db, "sess-other", _telegram_source(profile="other"))
        runner1, _ = _fake_runner(active_profile="default")
        adapter.gateway_runner = runner1
        r1 = await cli.post(
            f"/api/sessions/{sid_other}/wake",
            json={"event_id": "e1", "wake_text": "hi"},
            headers=AUTH,
        )
        p1 = await r1.json()
        assert r1.status == 409
        assert p1["outcome"] == "rejected"
        assert p1["reason"] == "wrong_profile"

        # Direction 2: gateway serves "other", session bound to "default".
        sid_default = _stamp_session(session_db, "sess-default", _telegram_source(profile="default"))
        runner2, _ = _fake_runner(active_profile="other")
        adapter.gateway_runner = runner2
        r2 = await cli.post(
            f"/api/sessions/{sid_default}/wake",
            json={"event_id": "e2", "wake_text": "hi"},
            headers=AUTH,
        )
        p2 = await r2.json()
        assert r2.status == 409
        assert p2["outcome"] == "rejected"
        assert p2["reason"] == "wrong_profile"

        # Sanity: matching profile is NOT rejected on profile grounds.
        sid_match = _stamp_session(session_db, "sess-match", _telegram_source(profile="default"))
        runner3, fake_adapter3 = _fake_runner(active_profile="default")
        adapter.gateway_runner = runner3
        r3 = await cli.post(
            f"/api/sessions/{sid_match}/wake",
            json={"event_id": "e3", "wake_text": "hi"},
            headers=AUTH,
        )
        p3 = await r3.json()
        assert r3.status == 200
        assert p3["outcome"] == "delivered"
        fake_adapter3.send.assert_awaited_once()


# ---------------------------------------------------------------------------
# Fail-closed routing (criterion 2)
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_wake_requires_bearer_auth(adapter, session_db):
    sid = _stamp_session(session_db, "auth-session", _telegram_source())
    runner, _ = _fake_runner()
    adapter.gateway_runner = runner
    app = _wake_app(adapter)
    async with TestClient(TestServer(app)) as cli:
        assert (await cli.post(f"/api/sessions/{sid}/wake", json={"event_id": "e", "wake_text": "hi"})).status == 401
        assert (await cli.post(f"/api/sessions/{sid}/wake", json={"event_id": "e", "wake_text": "hi"},
                               headers={"Authorization": "Bearer wrong"})).status == 401


@pytest.mark.asyncio
async def test_wake_rejects_missing_route(adapter, session_db):
    session_db.create_session("unbound-session", "api_server")  # no origin routing
    runner, fake_adapter = _fake_runner()
    adapter.gateway_runner = runner
    app = _wake_app(adapter)
    async with TestClient(TestServer(app)) as cli:
        resp = await cli.post(
            "/api/sessions/unbound-session/wake",
            json={"event_id": "e", "wake_text": "hi"},
            headers=AUTH,
        )
        payload = await resp.json()
    assert resp.status == 409
    assert payload["reason"] == "session_unbound"
    runner._handle_message.assert_not_awaited()
    fake_adapter.send.assert_not_awaited()


@pytest.mark.asyncio
async def test_wake_rejects_api_only_session(adapter, session_db):
    api_source = SessionSource(platform=Platform.API_SERVER, chat_id="n/a", chat_type="dm")
    session_db.create_session("api-session", "api_server")
    session_db.record_gateway_session_peer(
        "api-session", source="api_server", session_key="agent:main:api_server:dm:n/a",
        origin_json=json.dumps(api_source.to_dict()),
    )
    runner, _ = _fake_runner()
    adapter.gateway_runner = runner
    app = _wake_app(adapter)
    async with TestClient(TestServer(app)) as cli:
        resp = await cli.post(
            "/api/sessions/api-session/wake",
            json={"event_id": "e", "wake_text": "hi"},
            headers=AUTH,
        )
        payload = await resp.json()
    assert resp.status == 409
    assert payload["reason"] == "api_only_session"


# ---------------------------------------------------------------------------
# Idempotency (criterion 6) + concurrency (criterion 5)
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_wake_duplicate_event_runs_once(adapter, session_db):
    sid = _stamp_session(session_db, "dup-session", _telegram_source())
    runner, fake_adapter = _fake_runner(handle_message_return="once-only reply")
    adapter.gateway_runner = runner
    app = _wake_app(adapter)
    async with TestClient(TestServer(app)) as cli:
        first = await cli.post(f"/api/sessions/{sid}/wake", json={"event_id": "same", "wake_text": "hi"}, headers=AUTH)
        first_p = await first.json()
        second = await cli.post(f"/api/sessions/{sid}/wake", json={"event_id": "same", "wake_text": "hi"}, headers=AUTH)
        second_p = await second.json()
    assert first_p["outcome"] == "delivered"
    assert second_p["outcome"] == "duplicate"
    runner._handle_message.assert_awaited_once()
    fake_adapter.send.assert_awaited_once()


@pytest.mark.asyncio
async def test_wake_concurrent_same_session_one_delivered_one_busy(adapter, session_db):
    sid = _stamp_session(session_db, "concurrent-session", _telegram_source())
    release = asyncio.Event()
    handle_calls = []

    async def slow_handle(event):
        handle_calls.append(event)
        await release.wait()
        return "reply"

    fake_adapter = SimpleNamespace(send=AsyncMock(return_value=SendResult(success=True)))
    runner = SimpleNamespace(
        adapters={Platform.TELEGRAM: fake_adapter},
        _handle_message=slow_handle,
        _is_session_running=MagicMock(return_value=False),
        _session_key_for_source=MagicMock(return_value=SESSION_KEY),
        _active_profile_name=MagicMock(return_value="default"),
    )
    adapter.gateway_runner = runner
    app = _wake_app(adapter)
    async with TestClient(TestServer(app)) as cli:
        async def _wake(evt):
            r = await cli.post(f"/api/sessions/{sid}/wake", json={"event_id": evt, "wake_text": "x"}, headers=AUTH)
            return r.status, await r.json()

        fired = asyncio.gather(_wake("c1"), _wake("c2"))
        await asyncio.sleep(0.15)
        release.set()
        (s1, b1), (s2, b2) = await fired

    statuses = sorted([s1, s2])
    assert statuses == [200, 409], statuses
    bodies = {s1: b1, s2: b2}
    assert bodies[200]["outcome"] == "delivered"
    assert bodies[409]["reason"] == "session_busy"
    assert len(handle_calls) == 1
    assert fake_adapter.send.call_count == 1


# ---------------------------------------------------------------------------
# Capability advertisement (criterion 1) + validation
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_capabilities_advertise_session_wake(adapter):
    app = _wake_app(adapter)
    async with TestClient(TestServer(app)) as cli:
        resp = await cli.get("/v1/capabilities", headers=AUTH)
        data = await resp.json()
    assert data["features"]["session_wake"] is True
    assert data["endpoints"]["session_wake"] == {"method": "POST", "path": "/api/sessions/{session_id}/wake"}


@pytest.mark.asyncio
async def test_wake_rejects_missing_event_id_and_text(adapter, session_db):
    sid = _stamp_session(session_db, "valid-session", _telegram_source())
    runner, _ = _fake_runner()
    adapter.gateway_runner = runner
    app = _wake_app(adapter)
    async with TestClient(TestServer(app)) as cli:
        assert (await cli.post(f"/api/sessions/{sid}/wake", json={"wake_text": "hi"}, headers=AUTH)).status == 400
        assert (await cli.post(f"/api/sessions/{sid}/wake", json={"event_id": "e"}, headers=AUTH)).status == 400


# ---------------------------------------------------------------------------
# Compression continuity (controller round-2 finding)
# ---------------------------------------------------------------------------
def _seed_compression_child(db: SessionDB, parent_id: str, child_id: str,
                            source: SessionSource, session_key: str = SESSION_KEY) -> str:
    """End ``parent_id`` via compression and publish a durable child in its chain
    (parent_session_id link, same push route). Returns the child id."""
    db.end_session(parent_id, "compression")
    db.create_session(child_id, "telegram", parent_session_id=parent_id)
    db.record_gateway_session_peer(
        child_id,
        source="telegram",
        session_key=session_key,
        chat_id=source.chat_id,
        chat_type=source.chat_type,
        thread_id=source.thread_id,
        origin_json=json.dumps(source.to_dict()),
    )
    return child_id


def _capturing_runner(captured: dict, *, handle_message_return="child reply", busy=False):
    runner, fake_adapter = _fake_runner(handle_message_return=handle_message_return, busy=busy)

    async def _cap(event):
        captured["event"] = event
        return handle_message_return

    runner._handle_message = AsyncMock(side_effect=_cap)
    return runner, fake_adapter


@pytest.mark.asyncio
async def test_wake_compression_parent_resolves_to_live_child(adapter, session_db):
    """parent (compression-ended) -> live child: resolved=child, receipt names
    both IDs + lineage reason, the TIP (child) is pinned, send happens once."""
    source = _telegram_source()
    _stamp_session(session_db, "parent", source)
    _seed_compression_child(session_db, "parent", "child", source)

    captured: dict = {}
    runner, fake_adapter = _capturing_runner(captured)
    adapter.gateway_runner = runner
    app = _wake_app(adapter)
    async with TestClient(TestServer(app)) as cli:
        resp = await cli.post(
            "/api/sessions/parent/wake", json={"event_id": "e-c1", "wake_text": "hi"}, headers=AUTH)
        payload = await resp.json()

    assert resp.status == 200
    assert payload["outcome"] == "delivered"
    assert payload["requested_session_id"] == "parent"
    assert payload["resolved_session_id"] == "child"
    assert payload["lineage_reason"] == "compression_continuation"
    # The live child is pinned, not the ended parent.
    assert captured["event"].metadata["gateway_session_id"] == "child"
    fake_adapter.send.assert_awaited_once()


@pytest.mark.asyncio
async def test_wake_compression_multi_hop_resolves_to_tip(adapter, session_db):
    """parent -> mid (compression) -> tip (live): resolved is the multi-hop tip."""
    source = _telegram_source()
    _stamp_session(session_db, "parent", source)
    _seed_compression_child(session_db, "parent", "mid", source)
    _seed_compression_child(session_db, "mid", "tip", source)

    captured: dict = {}
    runner, _ = _capturing_runner(captured)
    adapter.gateway_runner = runner
    app = _wake_app(adapter)
    async with TestClient(TestServer(app)) as cli:
        resp = await cli.post(
            "/api/sessions/parent/wake", json={"event_id": "e-mh", "wake_text": "hi"}, headers=AUTH)
        payload = await resp.json()
    assert resp.status == 200
    assert payload["resolved_session_id"] == "tip"
    assert payload["lineage_reason"] == "compression_continuation"
    assert captured["event"].metadata["gateway_session_id"] == "tip"


@pytest.mark.asyncio
async def test_wake_rejects_unrelated_same_route_sibling(adapter, session_db):
    """parent is compression-ended with NO continuation; an unrelated live session
    shares the same route. The endpoint must NOT fall back to route-current lookup
    and wake the sibling."""
    source = _telegram_source()
    _stamp_session(session_db, "parent", source)
    db = session_db
    db.end_session("parent", "compression")
    _stamp_session(session_db, "sibling", source)  # independent live session, same route

    runner, fake_adapter = _fake_runner()
    adapter.gateway_runner = runner
    app = _wake_app(adapter)
    async with TestClient(TestServer(app)) as cli:
        resp = await cli.post(
            "/api/sessions/parent/wake", json={"event_id": "e-sib", "wake_text": "hi"}, headers=AUTH)
        payload = await resp.json()
    assert resp.status == 409
    assert payload["outcome"] == "rejected"
    assert payload["reason"] == "session_ended"
    runner._handle_message.assert_not_awaited()
    fake_adapter.send.assert_not_awaited()


@pytest.mark.asyncio
async def test_wake_compression_missing_or_ambiguous_child_rejected(adapter, session_db):
    """Missing continuation (ended, no child) and ambiguous tip (chain tip itself
    not live) are both fail-closed."""
    source = _telegram_source()
    runner, fake_adapter = _fake_runner()
    adapter.gateway_runner = runner
    app = _wake_app(adapter)

    # Missing: parent ended, no child.
    _stamp_session(session_db, "parent-missing", source)
    session_db.end_session("parent-missing", "compression")
    # Ambiguous: parent -> mid where mid is also compression-ended with no live child.
    _stamp_session(session_db, "parent-amb", source)
    _seed_compression_child(session_db, "parent-amb", "mid-amb", source)
    session_db.end_session("mid-amb", "compression")

    async with TestClient(TestServer(app)) as cli:
        r1 = await cli.post("/api/sessions/parent-missing/wake",
                            json={"event_id": "e-miss", "wake_text": "hi"}, headers=AUTH)
        p1 = await r1.json()
        r2 = await cli.post("/api/sessions/parent-amb/wake",
                            json={"event_id": "e-amb", "wake_text": "hi"}, headers=AUTH)
        p2 = await r2.json()
    assert r1.status == 409 and p1["reason"] == "session_ended"
    assert r2.status == 409 and p2["reason"] == "session_ended"
    runner._handle_message.assert_not_awaited()
    fake_adapter.send.assert_not_awaited()


@pytest.mark.asyncio
async def test_wake_rejects_compression_tip_with_foreign_route(adapter, session_db):
    """The resolved tip must carry the same push route as the requested chain; a
    chain child stamped onto a foreign route is rejected (not silently used)."""
    source = _telegram_source()
    _stamp_session(session_db, "parent", source)
    _seed_compression_child(
        session_db, "parent", "child",
        source, session_key="agent:main:telegram:dm:999:other",  # foreign route
    )

    runner, fake_adapter = _fake_runner()
    adapter.gateway_runner = runner
    app = _wake_app(adapter)
    async with TestClient(TestServer(app)) as cli:
        resp = await cli.post(
            "/api/sessions/parent/wake", json={"event_id": "e-foreign", "wake_text": "hi"}, headers=AUTH)
        payload = await resp.json()
    assert resp.status == 409
    assert payload["reason"] == "session_unbound"
    runner._handle_message.assert_not_awaited()
    fake_adapter.send.assert_not_awaited()


@pytest.mark.asyncio
async def test_wake_duplicate_across_parent_sends_once_to_child(adapter, session_db):
    """A duplicate event on the requested parent returns the prior result and
    sends exactly once — to the resolved child, not the ended parent."""
    source = _telegram_source()
    _stamp_session(session_db, "parent", source)
    _seed_compression_child(session_db, "parent", "child", source)

    captured: dict = {}
    runner, fake_adapter = _capturing_runner(captured)
    adapter.gateway_runner = runner
    app = _wake_app(adapter)
    async with TestClient(TestServer(app)) as cli:
        first = await cli.post(
            "/api/sessions/parent/wake", json={"event_id": "dup", "wake_text": "hi"}, headers=AUTH)
        first_p = await first.json()
        second = await cli.post(
            "/api/sessions/parent/wake", json={"event_id": "dup", "wake_text": "hi"}, headers=AUTH)
        second_p = await second.json()
    assert first_p["outcome"] == "delivered"
    assert first_p["resolved_session_id"] == "child"
    assert second_p["outcome"] == "duplicate"
    assert second_p["resolved_session_id"] == "child"  # still the resolved child
    assert second_p["lineage_reason"] == "compression_continuation"
    # Ran / sent exactly once.
    runner._handle_message.assert_awaited_once()
    fake_adapter.send.assert_awaited_once()
