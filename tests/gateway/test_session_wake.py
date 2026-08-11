"""Focused tests for the exact-session wake endpoint (ELM-716).

POST /api/sessions/{session_id}/wake resolves an exact stored session to its
original live messaging adapter, runs one assistant turn, and pushes the reply
back through that adapter. These tests prove the eight required behaviours:

1. auth required
2. exact Telegram session delivery (chat + thread route)
3. wrong / missing route rejected
4. API-only session rejected
5. duplicate event runs / sends once
6. concurrent wake deferred / rejected safely
7. capability advertisement
8. (existing session-chat suite stays green — run separately)
"""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from gateway.config import Platform, PlatformConfig
from gateway.platforms.api_server import APIServerAdapter
from gateway.platforms.base import SendResult
from gateway.session import SessionSource
from hermes_state import SessionDB

AUTH = {"Authorization": "Bearer sk-test"}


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


def _telegram_source() -> SessionSource:
    return SessionSource(
        platform=Platform.TELEGRAM,
        chat_id="246672479",
        chat_type="dm",
        user_id="246672479",
        thread_id="1294097",
        profile="default",
    )


def _stamp_telegram_session(db: SessionDB, session_id: str) -> str:
    """Create a stored session whose origin is an exact Telegram DM thread.

    Returns the session_id (the stored session is addressed by id, not source).
    """
    source = _telegram_source()
    db.create_session(session_id, "telegram")
    db.record_gateway_session_peer(
        session_id,
        source="telegram",
        session_key="agent:main:telegram:dm:246672479:1294097",
        chat_id="246672479",
        chat_type="dm",
        thread_id="1294097",
        origin_json=json.dumps(source.to_dict()),
    )
    return session_id


def _fake_runner(handle_message_return="reply to the wake"):
    """A minimal stand-in for GatewayRunner: _handle_message + adapters map."""
    fake_adapter = SimpleNamespace()
    fake_adapter.send = AsyncMock(return_value=SendResult(success=True))
    runner = SimpleNamespace(
        adapters={Platform.TELEGRAM: fake_adapter},
        _handle_message=AsyncMock(return_value=handle_message_return),
    )
    return runner, fake_adapter


# ---------------------------------------------------------------------------
# 1. Auth required
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_wake_requires_bearer_auth(adapter, session_db):
    sid = _stamp_telegram_session(session_db, "auth-session")
    runner, _ = _fake_runner()
    adapter.gateway_runner = runner
    app = _wake_app(adapter)
    async with TestClient(TestServer(app)) as cli:
        # No Authorization header → 401
        resp = await cli.post(f"/api/sessions/{sid}/wake", json={"event_id": "e1", "wake_text": "hi"})
        assert resp.status == 401
        # Wrong token → 401
        resp = await cli.post(
            f"/api/sessions/{sid}/wake",
            json={"event_id": "e1", "wake_text": "hi"},
            headers={"Authorization": "Bearer wrong-key"},
        )
        assert resp.status == 401


# ---------------------------------------------------------------------------
# 2. Exact Telegram session delivery through the original chat/thread route
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_wake_delivers_through_exact_telegram_route(adapter, session_db):
    sid = _stamp_telegram_session(session_db, "tg-session")
    runner, fake_adapter = _fake_runner(handle_message_return="assistant answer")
    adapter.gateway_runner = runner
    app = _wake_app(adapter)
    async with TestClient(TestServer(app)) as cli:
        resp = await cli.post(
            f"/api/sessions/{sid}/wake",
            json={"event_id": "e-deliver", "wake_text": "ping"},
            headers=AUTH,
        )
        assert resp.status == 200
        payload = await resp.json()

    # The turn ran once, on an internal synthetic event carrying the exact source.
    runner._handle_message.assert_awaited_once()
    event = runner._handle_message.call_args.args[0]
    assert event.internal is True
    assert event.text == "ping"
    assert event.source.platform is Platform.TELEGRAM
    assert event.source.chat_id == "246672479"
    assert event.source.thread_id == "1294097"
    # The reply was pushed through the original adapter on the exact route.
    fake_adapter.send.assert_awaited_once_with(
        chat_id="246672479",
        content="assistant answer",
        metadata={"thread_id": "1294097"},
    )
    assert payload["object"] == "hermes.session.wake"
    assert payload["session_id"] == "tg-session"
    assert payload["event_id"] == "e-deliver"
    assert payload["outcome"] == "delivered"
    assert payload["delivered"] is True
    assert payload["platform"] == "telegram"
    # No credentials / raw routing index leaked in the receipt.
    assert "session_key" not in payload
    assert "chat_id" not in payload
    assert "thread_id" not in payload


# ---------------------------------------------------------------------------
# 3. Wrong / missing route rejected (fail-closed, no fallback recipient)
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_wake_rejects_missing_route(adapter, session_db):
    # Session exists but carries no origin routing (e.g. created via POST /api/sessions).
    session_db.create_session("unbound-session", "api_server")
    runner, fake_adapter = _fake_runner()
    adapter.gateway_runner = runner
    app = _wake_app(adapter)
    async with TestClient(TestServer(app)) as cli:
        resp = await cli.post(
            "/api/sessions/unbound-session/wake",
            json={"event_id": "e1", "wake_text": "hi"},
            headers=AUTH,
        )
        assert resp.status == 409
        payload = await resp.json()
    assert payload["outcome"] == "rejected"
    assert payload["reason"] == "session_unbound"
    assert payload["delivered"] is False
    runner._handle_message.assert_not_awaited()
    fake_adapter.send.assert_not_awaited()


@pytest.mark.asyncio
async def test_wake_rejects_unknown_session(adapter, session_db):
    runner, _ = _fake_runner()
    adapter.gateway_runner = runner
    app = _wake_app(adapter)
    async with TestClient(TestServer(app)) as cli:
        resp = await cli.post(
            "/api/sessions/does-not-exist/wake",
            json={"event_id": "e1", "wake_text": "hi"},
            headers=AUTH,
        )
        assert resp.status == 404
        payload = await resp.json()
    assert payload["outcome"] == "rejected"
    assert payload["reason"] == "session_not_found"


# ---------------------------------------------------------------------------
# 4. API-only session rejected
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_wake_rejects_api_only_session(adapter, session_db):
    api_source = SessionSource(platform=Platform.API_SERVER, chat_id="n/a", chat_type="dm")
    session_db.create_session("api-session", "api_server")
    session_db.record_gateway_session_peer(
        "api-session",
        source="api_server",
        session_key="agent:main:api_server:dm:n/a",
        origin_json=json.dumps(api_source.to_dict()),
    )
    runner, fake_adapter = _fake_runner()
    # Even if an api_server adapter were registered, the platform is non-push.
    runner.adapters[Platform.API_SERVER] = SimpleNamespace(send=AsyncMock())
    adapter.gateway_runner = runner
    app = _wake_app(adapter)
    async with TestClient(TestServer(app)) as cli:
        resp = await cli.post(
            "/api/sessions/api-session/wake",
            json={"event_id": "e1", "wake_text": "hi"},
            headers=AUTH,
        )
        assert resp.status == 409
        payload = await resp.json()
    assert payload["outcome"] == "rejected"
    assert payload["reason"] == "api_only_session"
    runner._handle_message.assert_not_awaited()
    fake_adapter.send.assert_not_awaited()


# ---------------------------------------------------------------------------
# 5. Duplicate event runs / sends once
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_wake_duplicate_event_runs_once(adapter, session_db):
    sid = _stamp_telegram_session(session_db, "dup-session")
    runner, fake_adapter = _fake_runner(handle_message_return="once-only reply")
    adapter.gateway_runner = runner
    app = _wake_app(adapter)
    async with TestClient(TestServer(app)) as cli:
        first = await cli.post(
            f"/api/sessions/{sid}/wake",
            json={"event_id": "same-event", "wake_text": "hi"},
            headers=AUTH,
        )
        first_p = await first.json()
        second = await cli.post(
            f"/api/sessions/{sid}/wake",
            json={"event_id": "same-event", "wake_text": "hi"},
            headers=AUTH,
        )
        second_p = await second.json()
    assert first.status == 200
    assert second.status == 200
    assert first_p["outcome"] == "delivered"
    assert second_p["outcome"] == "duplicate"
    assert second_p["session_id"] == sid
    # The agent turn and the adapter push each happened exactly once.
    runner._handle_message.assert_awaited_once()
    fake_adapter.send.assert_awaited_once()


# ---------------------------------------------------------------------------
# 6. Concurrent wake for the same session is deferred / rejected safely
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_wake_concurrent_same_session_one_delivered_one_busy(adapter, session_db):
    sid = _stamp_telegram_session(session_db, "concurrent-session")
    release = asyncio.Event()
    handle_calls = []

    async def slow_handle_message(event):
        handle_calls.append(event)
        await release.wait()  # hold the first wake in-flight so the second sees it busy
        return "reply"

    fake_adapter = SimpleNamespace(send=AsyncMock(return_value=SendResult(success=True)))
    runner = SimpleNamespace(adapters={Platform.TELEGRAM: fake_adapter}, _handle_message=slow_handle_message)
    adapter.gateway_runner = runner
    app = _wake_app(adapter)
    async with TestClient(TestServer(app)) as cli:
        async def _wake(evt):
            r = await cli.post(
                f"/api/sessions/{sid}/wake",
                json={"event_id": evt, "wake_text": "x"},
                headers=AUTH,
            )
            return r.status, await r.json()

        fired = asyncio.gather(_wake("c1"), _wake("c2"))
        await asyncio.sleep(0.15)  # let both requests start; the second must observe busy
        release.set()
        (s1, _b1), (s2, _b2) = await fired

    statuses = sorted([s1, s2])
    assert statuses == [200, 409], statuses
    bodies = {s1: _b1, s2: _b2}
    assert bodies[200]["outcome"] == "delivered"
    assert bodies[409]["outcome"] == "rejected"
    assert bodies[409]["reason"] == "session_busy"
    assert bodies[409]["retryable"] is True
    # Exactly one turn ran and exactly one push happened — no race, no double-send.
    assert len(handle_calls) == 1
    assert fake_adapter.send.call_count == 1


# ---------------------------------------------------------------------------
# 7. Capability advertisement
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_capabilities_advertise_session_wake(adapter):
    app = _wake_app(adapter)
    async with TestClient(TestServer(app)) as cli:
        resp = await cli.get("/v1/capabilities", headers=AUTH)
        assert resp.status == 200
        data = await resp.json()
    assert data["features"]["session_wake"] is True
    assert data["endpoints"]["session_wake"] == {
        "method": "POST",
        "path": "/api/sessions/{session_id}/wake",
    }


# ---------------------------------------------------------------------------
# Input validation (supports the auth-required surface)
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_wake_rejects_missing_event_id_and_text(adapter, session_db):
    sid = _stamp_telegram_session(session_db, "valid-session")
    runner, _ = _fake_runner()
    adapter.gateway_runner = runner
    app = _wake_app(adapter)
    async with TestClient(TestServer(app)) as cli:
        resp = await cli.post(f"/api/sessions/{sid}/wake", json={"wake_text": "hi"}, headers=AUTH)
        assert resp.status == 400
        resp = await cli.post(f"/api/sessions/{sid}/wake", json={"event_id": "e1"}, headers=AUTH)
        assert resp.status == 400
