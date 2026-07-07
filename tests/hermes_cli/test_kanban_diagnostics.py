"""Tests for hermes_cli.kanban_diagnostics — rule-engine that produces
structured distress signals (diagnostics) for kanban tasks.

These tests exercise each rule in isolation using minimal in-memory
task/event/run fixtures (no DB) plus a few integration-style cases
that round-trip through the real kanban_db to make sure the rule
engine works on sqlite3.Row objects as well as dataclasses.
"""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_diagnostics as kd


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


def _task(**overrides):
    base = {
        "id": "t_demo00",
        "title": "demo task",
        "assignee": "demo",
        "status": "ready",
        "consecutive_failures": 0,
        "last_failure_error": None,
    }
    base.update(overrides)
    return base


def _event(kind, ts=None, **payload):
    return {
        "kind": kind,
        "created_at": int(ts if ts is not None else time.time()),
        "payload": payload or None,
    }


def _run(outcome="completed", run_id=1, error=None):
    return {
        "id": run_id,
        "outcome": outcome,
        "error": error,
    }


# ---------------------------------------------------------------------------
# Each rule — positive + negative + clearing
# ---------------------------------------------------------------------------


def test_hallucinated_cards_fires_on_blocked_event():
    task = _task(status="ready")
    events = [
        _event("created", ts=100),
        _event(
            "completion_blocked_hallucination",
            ts=200,
            phantom_cards=["t_bad1", "t_bad2"],
            verified_cards=["t_good1"],
        ),
    ]
    # ``now=300`` keeps the synthetic event timestamps in scope without
    # tripping the stranded_in_ready rule (events are 100/200 epoch
    # which time.time() would treat as ~50yr old).
    diags = kd.compute_task_diagnostics(task, events, [], now=300)
    halluc = [d for d in diags if d.kind == "hallucinated_cards"]
    assert len(halluc) == 1
    d = halluc[0]
    assert d.severity == "error"
    assert d.data["phantom_ids"] == ["t_bad1", "t_bad2"]
    # Generic recovery actions always available; comment action too.
    kinds = [a.kind for a in d.actions]
    assert "comment" in kinds
    assert "reassign" in kinds


def test_hallucinated_cards_clears_on_subsequent_completion():
    task = _task(status="done")
    events = [
        _event("completion_blocked_hallucination", ts=100, phantom_cards=["t_x"]),
        _event("completed", ts=200, summary="retry worked"),
    ]
    diags = kd.compute_task_diagnostics(task, events, [])
    assert diags == []


def test_prose_phantom_refs_fires_after_clean_completion():
    # Prose scan emits its event AFTER the completed event in the DB
    # path, but a subsequent clean completion clears it. Phantom id
    # must be valid hex — the scanner regex is ``t_[a-f0-9]{8,}``.
    task = _task(status="done")
    events = [
        _event("completed", ts=100, summary="referenced t_bad", result_len=0),
        _event(
            "suspected_hallucinated_references",
            ts=101,
            phantom_refs=["t_deadbeef99"],
            source="completion_summary",
        ),
    ]
    diags = kd.compute_task_diagnostics(task, events, [])
    assert len(diags) == 1
    assert diags[0].kind == "prose_phantom_refs"
    assert diags[0].severity == "warning"
    assert diags[0].data["phantom_refs"] == ["t_deadbeef99"]


def test_prose_phantom_refs_clears_on_later_clean_edit():
    task = _task(status="done")
    events = [
        _event("completed", ts=100, summary="bad"),
        _event(
            "suspected_hallucinated_references", ts=101, phantom_refs=["t_ffff0000cc"]
        ),
        _event("edited", ts=200, fields=["result", "summary"]),
    ]
    diags = kd.compute_task_diagnostics(task, events, [])
    assert diags == []


def test_repeated_failures_fires_at_threshold_on_spawn():
    """A task with multiple spawn_failed runs gets a spawn-flavoured
    diagnostic (title mentions 'spawn', suggested action is ``doctor``).
    """
    task = _task(
        status="ready",
        consecutive_failures=3,
        last_failure_error="Profile 'debugger' does not exist",
    )
    runs = [
        _run(outcome="spawn_failed", run_id=1),
        _run(outcome="spawn_failed", run_id=2),
        _run(outcome="spawn_failed", run_id=3),
    ]
    diags = kd.compute_task_diagnostics(task, [], runs)
    assert len(diags) == 1
    d = diags[0]
    assert d.kind == "repeated_failures"
    assert d.severity == "error"
    # CLI hints are what operators actually need here.
    suggested = [a.label for a in d.actions if a.suggested]
    assert any("doctor" in s for s in suggested)


def test_repeated_failures_fires_on_timeout_loop():
    """The rule surfaces for timeout loops too — that's the point of
    unifying the counter. Suggested action is 'check logs', not
    'fix profile'."""
    task = _task(
        status="ready",
        consecutive_failures=3,
        last_failure_error="elapsed 600s > limit 300s",
    )
    runs = [
        _run(outcome="timed_out", run_id=1),
        _run(outcome="timed_out", run_id=2),
        _run(outcome="timed_out", run_id=3),
    ]
    diags = kd.compute_task_diagnostics(task, [], runs)
    assert len(diags) == 1
    d = diags[0]
    assert d.kind == "repeated_failures"
    assert d.data["most_recent_outcome"] == "timed_out"
    suggested = [a.label for a in d.actions if a.suggested]
    assert any("log" in s.lower() for s in suggested)


def test_repeated_failures_escalates_to_critical():
    task = _task(consecutive_failures=6, last_failure_error="boom")
    diags = kd.compute_task_diagnostics(task, [], [])
    assert diags[0].severity == "critical"


def test_repeated_failures_below_threshold_silent():
    task = _task(consecutive_failures=1)
    assert kd.compute_task_diagnostics(task, [], []) == []


def test_repeated_failures_default_matches_dispatcher_failure_limit():
    """Default dispatcher auto-blocks at 2 failures, so diagnostics must
    also surface at 2 instead of waiting for the stale threshold of 3.
    """
    task = _task(
        status="blocked",
        consecutive_failures=2,
        last_failure_error="elapsed 600s > limit 300s",
    )
    runs = [_run(outcome="timed_out", run_id=1)]
    diags = kd.compute_task_diagnostics(task, [], runs)
    repeated = [d for d in diags if d.kind == "repeated_failures"]
    assert len(repeated) == 1
    d = repeated[0]
    assert d.data["failure_threshold"] == 2
    assert d.data["failure_limit"] == 2
    assert "default 5" not in d.detail
    assert "configured for 2" in d.detail


def test_repeated_failures_derives_threshold_from_kanban_failure_limit():
    task = _task(
        status="ready",
        consecutive_failures=2,
        last_failure_error="Profile 'debugger' does not exist",
    )
    runs = [_run(outcome="spawn_failed", run_id=1)]
    assert (
        kd.compute_task_diagnostics(task, [], runs, config={"failure_limit": 4}) == []
    )

    task = _task(
        status="blocked",
        consecutive_failures=4,
        last_failure_error="Profile 'debugger' does not exist",
    )
    diags = kd.compute_task_diagnostics(task, [], runs, config={"failure_limit": 4})
    repeated = [d for d in diags if d.kind == "repeated_failures"]
    assert len(repeated) == 1
    assert repeated[0].data["failure_threshold"] == 4
    assert repeated[0].data["failure_limit"] == 4


def test_repeated_failures_explicit_threshold_overrides_failure_limit():
    task = _task(
        status="ready",
        consecutive_failures=3,
        last_failure_error="Profile 'debugger' does not exist",
    )
    runs = [_run(outcome="spawn_failed", run_id=1)]
    diags = kd.compute_task_diagnostics(
        task, [], runs, config={"failure_limit": 5, "failure_threshold": 3}
    )
    repeated = [d for d in diags if d.kind == "repeated_failures"]
    assert len(repeated) == 1
    assert repeated[0].data["failure_threshold"] == 3
    assert repeated[0].data["failure_limit"] == 5


def test_config_from_kanban_config_preserves_explicit_diagnostics_threshold():
    cfg = kd.config_from_kanban_config({
        "failure_limit": 5,
        "diagnostics": {"failure_threshold": 3},
    })
    assert cfg["failure_threshold"] == 3
    assert cfg["failure_limit"] == 5


def test_repeated_crashes_counts_trailing_streak_only():
    task = _task(status="ready", assignee="crashy")
    runs = [
        _run(outcome="completed", run_id=1),
        _run(outcome="crashed", run_id=2, error="OOM"),
        _run(outcome="crashed", run_id=3, error="OOM again"),
    ]
    diags = kd.compute_task_diagnostics(task, [], runs)
    assert len(diags) == 1
    d = diags[0]
    assert d.kind == "repeated_crashes"
    # 2 consecutive crashes at the end → default threshold 2 → error severity.
    assert d.severity == "error"
    assert d.data["consecutive_crashes"] == 2


def test_repeated_crashes_breaks_on_recent_success():
    task = _task(status="ready", assignee="fixed")
    runs = [
        _run(outcome="crashed", run_id=1),
        _run(outcome="crashed", run_id=2),
        _run(outcome="completed", run_id=3),
    ]
    assert kd.compute_task_diagnostics(task, [], runs) == []


def test_repeated_crashes_escalates_on_many_crashes():
    task = _task(status="ready", assignee="x")
    runs = [_run(outcome="crashed", run_id=i) for i in range(1, 6)]  # 5 in a row
    diags = kd.compute_task_diagnostics(task, [], runs)
    assert diags[0].severity == "critical"


def test_stuck_in_blocked_fires_past_threshold():
    now = int(time.time())
    task = _task(status="blocked")
    events = [
        _event("blocked", ts=now - 3600 * 48, reason="needs approval"),
    ]
    diags = kd.compute_task_diagnostics(
        task,
        events,
        [],
        now=now,
    )
    assert len(diags) == 1
    d = diags[0]
    assert d.kind == "stuck_in_blocked"
    assert d.severity == "warning"
    assert d.data["age_hours"] >= 48


def test_stuck_in_blocked_silent_with_recent_comment():
    now = int(time.time())
    task = _task(status="blocked")
    events = [
        _event("blocked", ts=now - 3600 * 48),
        _event("commented", ts=now - 3600 * 2, author="human"),
    ]
    assert kd.compute_task_diagnostics(task, events, [], now=now) == []


def test_stuck_in_blocked_silent_when_not_blocked():
    task = _task(status="ready")
    events = [_event("blocked", ts=1000)]
    assert kd.compute_task_diagnostics(task, events, [], now=9999999) == []


def test_repeated_crashes_surfaces_actual_error_in_title():
    """The title should lead with the actual error text so operators
    see WHAT broke (e.g. rate-limit, auth, OOM) without opening logs.
    """
    task = _task(status="ready", assignee="x")
    runs = [
        _run(outcome="crashed", run_id=1, error="openai: 429 Too Many Requests"),
        _run(outcome="crashed", run_id=2, error="openai: 429 Too Many Requests"),
    ]
    diags = kd.compute_task_diagnostics(task, [], runs)
    assert len(diags) == 1
    d = diags[0]
    assert "429" in d.title
    assert "Too Many Requests" in d.title
    # Full error in detail.
    assert "429 Too Many Requests" in d.detail


def test_repeated_crashes_no_error_fallback_title():
    task = _task(status="ready", assignee="x")
    runs = [
        _run(outcome="crashed", run_id=1, error=None),
        _run(outcome="crashed", run_id=2, error=None),
    ]
    diags = kd.compute_task_diagnostics(task, [], runs)
    assert "no error recorded" in diags[0].title


def test_repeated_failures_surfaces_actual_error_in_title():
    task = _task(
        consecutive_failures=5,
        last_failure_error="insufficient_quota: billing limit reached",
    )
    diags = kd.compute_task_diagnostics(task, [], [])
    assert len(diags) == 1
    d = diags[0]
    assert "insufficient_quota" in d.title or "billing limit" in d.title
    assert "insufficient_quota" in d.detail


def test_repeated_crashes_truncates_huge_tracebacks():
    """Full Python tracebacks can be tens of KB. The title stays one
    line (≤160 chars); the detail caps at 500 chars + ellipsis so the
    card doesn't explode visually."""
    huge = "Traceback (most recent call last):\n" + ("  File\n" * 500)
    task = _task(status="ready")
    runs = [
        _run(outcome="crashed", run_id=1, error=huge),
        _run(outcome="crashed", run_id=2, error=huge),
    ]
    diags = kd.compute_task_diagnostics(task, [], runs)
    d = diags[0]
    # Title only the first line, capped.
    assert "\n" not in d.title
    assert len(d.title) < 250
    # Detail contains the snippet with ellipsis.
    assert d.detail.endswith("…") or len(d.detail) < 700


# ---------------------------------------------------------------------------
# Severity sorting
# ---------------------------------------------------------------------------


def test_diagnostics_sorted_critical_first():
    """A task with both a critical (many spawn failures) and a warning
    (prose phantoms) diagnostic should list the critical one first."""
    task = _task(status="done", consecutive_failures=10, last_failure_error="nope")
    events = [
        _event("completed", ts=100, summary="referenced t_missing"),
        _event(
            "suspected_hallucinated_references", ts=101, phantom_refs=["t_missing11"]
        ),
    ]
    diags = kd.compute_task_diagnostics(task, events, [])
    kinds = [d.kind for d in diags]
    assert kinds[0] == "repeated_failures"  # critical
    assert "prose_phantom_refs" in kinds


# ---------------------------------------------------------------------------
# Integration — runs through real kanban_db so sqlite.Row fields work
# ---------------------------------------------------------------------------


def test_engine_works_on_sqlite_row_objects(kanban_home):
    """Regression: the rule functions must handle sqlite3.Row (which
    supports mapping access but not attribute access and isn't a dict)
    as well as dataclass Task / plain dict. The API layer passes Row
    objects directly.
    """
    conn = kb.connect()
    try:
        parent = kb.create_task(conn, title="p", assignee="w")
        real = kb.create_task(conn, title="r", assignee="x", created_by="w")
        with pytest.raises(kb.HallucinatedCardsError):
            kb.complete_task(
                conn,
                parent,
                summary="with phantom",
                created_cards=[real, "t_deadbeef1"],
            )
        # Pull Row objects the way the API helper does.
        row = conn.execute(
            "SELECT * FROM tasks WHERE id = ?",
            (parent,),
        ).fetchone()
        events = list(
            conn.execute(
                "SELECT * FROM task_events WHERE task_id = ? ORDER BY id",
                (parent,),
            ).fetchall()
        )
        runs = list(
            conn.execute(
                "SELECT * FROM task_runs WHERE task_id = ? ORDER BY id",
                (parent,),
            ).fetchall()
        )
        diags = kd.compute_task_diagnostics(row, events, runs)
        assert len(diags) == 1
        assert diags[0].kind == "hallucinated_cards"
        assert "t_deadbeef1" in diags[0].data["phantom_ids"]
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Error-tolerance: a broken rule shouldn't 500 the whole compute call
# ---------------------------------------------------------------------------


def test_broken_rule_is_isolated(monkeypatch):
    def _bad_rule(task, events, runs, now, cfg):
        raise RuntimeError("synthetic rule bug")

    # Insert a broken rule at the front of the registry; subsequent
    # rules should still run and produce their diagnostics.
    monkeypatch.setattr(kd, "_RULES", [_bad_rule] + kd._RULES)

    task = _task(consecutive_failures=5, last_failure_error="e")
    diags = kd.compute_task_diagnostics(task, [], [])
    # The broken rule silently drops, the real one still fires.
    kinds = [d.kind for d in diags]
    assert "repeated_failures" in kinds


# ---------------------------------------------------------------------------
# stranded_in_ready
#
# Surfaces ready tasks that nobody has claimed within the threshold.
# Identity-agnostic by design: catches typo'd assignees, deleted profiles,
# down external worker pools, and misconfigured dispatchers in one rule.
# ---------------------------------------------------------------------------


def test_stranded_in_ready_fires_when_age_exceeds_threshold():
    """Default threshold = 30 min. A ready task promoted 45 min ago
    with no claim should fire as a warning."""
    now = 100_000
    task = _task(status="ready", assignee="demo", claim_lock=None)
    # 45 min = 2700s, threshold = 1800s.
    events = [_event("created", ts=now - 45 * 60)]
    diags = kd.compute_task_diagnostics(task, events, [], now=now)
    stranded = [d for d in diags if d.kind == "stranded_in_ready"]
    assert len(stranded) == 1
    assert stranded[0].severity == "warning"
    assert stranded[0].data["age_seconds"] == 45 * 60
    assert stranded[0].data["assignee"] == "demo"


def test_stranded_in_ready_silent_below_threshold():
    """A ready task only 10 min old should NOT fire."""
    now = 100_000
    task = _task(status="ready", assignee="demo", claim_lock=None)
    events = [_event("created", ts=now - 10 * 60)]
    diags = kd.compute_task_diagnostics(task, events, [], now=now)
    assert [d for d in diags if d.kind == "stranded_in_ready"] == []


def test_stranded_in_ready_skips_non_ready_status():
    """Tasks not in ready status are out of scope (running tasks have
    their own crash / failure rules)."""
    now = 100_000
    for status in ("running", "blocked", "done", "todo", "triage"):
        task = _task(status=status, assignee="demo")
        events = [_event("created", ts=now - 6 * 3600)]
        diags = kd.compute_task_diagnostics(task, events, [], now=now)
        assert [d for d in diags if d.kind == "stranded_in_ready"] == [], status


def test_stranded_in_ready_skips_unassigned_tasks():
    """Empty assignee = `skipped_unassigned` on the dispatcher already.
    Don't double-flag here."""
    now = 100_000
    task = _task(status="ready", assignee="", claim_lock=None)
    events = [_event("created", ts=now - 6 * 3600)]
    diags = kd.compute_task_diagnostics(task, events, [], now=now)
    assert [d for d in diags if d.kind == "stranded_in_ready"] == []


def test_stranded_in_ready_skips_claimed_tasks():
    """A live claim_lock means a worker is on it — even an old one. Don't
    second-guess: the run-level liveness signal owns that decision."""
    now = 100_000
    task = _task(
        status="ready",
        assignee="demo",
        claim_lock="run_xyz",
    )
    events = [_event("created", ts=now - 6 * 3600)]
    diags = kd.compute_task_diagnostics(task, events, [], now=now)
    assert [d for d in diags if d.kind == "stranded_in_ready"] == []


def test_stranded_in_ready_uses_latest_ready_transition():
    """When multiple ready-transition events exist, the rule should
    age-from the most recent — a task reclaimed 20 min ago is NOT
    stranded for 6h even if it was first created 6h ago."""
    now = 100_000
    task = _task(status="ready", assignee="demo")
    events = [
        _event("created", ts=now - 6 * 3600),  # 6 h ago
        _event("reclaimed", ts=now - 20 * 60),  # 20 min ago — wins
    ]
    diags = kd.compute_task_diagnostics(task, events, [], now=now)
    assert [d for d in diags if d.kind == "stranded_in_ready"] == []


def test_stranded_in_ready_severity_escalates_with_age():
    """warning → error → critical at 2x and 6x threshold."""
    now = 100_000
    task = _task(status="ready", assignee="demo")
    # Default threshold = 1800s.
    cases = [
        (45 * 60, "warning"),  # 1.5x → warning
        (90 * 60, "error"),  # 3x → error
        (4 * 3600, "critical"),  # 8x → critical
    ]
    for age, expected in cases:
        events = [_event("created", ts=now - age)]
        diags = kd.compute_task_diagnostics(task, events, [], now=now)
        stranded = [d for d in diags if d.kind == "stranded_in_ready"]
        assert len(stranded) == 1, f"age={age}"
        assert stranded[0].severity == expected, (
            f"age={age} expected {expected}, got {stranded[0].severity}"
        )


def test_stranded_in_ready_respects_config_override():
    """Config override changes the threshold."""
    now = 100_000
    task = _task(status="ready", assignee="demo")
    events = [_event("created", ts=now - 10 * 60)]  # 10 min
    # Default 30 min — wouldn't fire.
    diags = kd.compute_task_diagnostics(task, events, [], now=now)
    assert [d for d in diags if d.kind == "stranded_in_ready"] == []
    # Lower the threshold to 5 min — now it fires.
    diags = kd.compute_task_diagnostics(
        task,
        events,
        [],
        now=now,
        config={"stranded_threshold_seconds": 5 * 60},
    )
    stranded = [d for d in diags if d.kind == "stranded_in_ready"]
    assert len(stranded) == 1


def test_stranded_in_ready_falls_back_to_created_at():
    """When events have no ready-transition kind, the rule falls back
    to the task's ``created_at`` so an ancient stranded task isn't
    invisible just because its events got pruned."""
    now = 100_000
    task = _task(
        status="ready",
        assignee="demo",
        created_at=now - 4 * 3600,
    )
    # No qualifying events.
    events = [_event("commented", ts=now - 100)]
    diags = kd.compute_task_diagnostics(task, events, [], now=now)
    stranded = [d for d in diags if d.kind == "stranded_in_ready"]
    assert len(stranded) == 1
    assert stranded[0].data["age_seconds"] == 4 * 3600


def test_stranded_in_ready_works_on_real_db_row(kanban_home):
    """Round-trip through real kanban_db.connect() — confirms the rule
    works on sqlite3.Row objects, not just dicts."""
    import time as _t

    conn = kb.connect()
    try:
        # Create a task and force its created_at into the past.
        tid = kb.create_task(conn, title="stranded one", assignee="ghost")
        old_ts = int(_t.time()) - 90 * 60  # 90 min old
        conn.execute(
            "UPDATE tasks SET status = 'ready', created_at = ? WHERE id = ?",
            (old_ts, tid),
        )
        conn.commit()

        task_row = conn.execute("SELECT * FROM tasks WHERE id = ?", (tid,)).fetchone()
        events = list(
            conn.execute(
                "SELECT * FROM task_events WHERE task_id = ? ORDER BY created_at",
                (tid,),
            ).fetchall()
        )
        # Override created event timestamps too so age calc lines up.
        conn.execute(
            "UPDATE task_events SET created_at = ? WHERE task_id = ?",
            (old_ts, tid),
        )
        conn.commit()
        events = list(
            conn.execute(
                "SELECT * FROM task_events WHERE task_id = ?",
                (tid,),
            ).fetchall()
        )

        diags = kd.compute_task_diagnostics(task_row, events, [])
        stranded = [d for d in diags if d.kind == "stranded_in_ready"]
        assert len(stranded) == 1
        assert stranded[0].data["assignee"] == "ghost"
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# triage_aux_unavailable rule — auto-decompose aware
# ---------------------------------------------------------------------------


def _triage_task():
    return _task(id="t_triage1", status="triage")


def test_triage_aux_unavailable_silent_without_config_context():
    """Low-level callers passing no config dict should not see this rule."""
    diags = kd.compute_task_diagnostics(_triage_task(), [], [])
    assert [d for d in diags if d.kind == "triage_aux_unavailable"] == []


def test_triage_aux_unavailable_silent_when_main_model_visible():
    """Default `provider: auto` falls back to the main model — no warning."""
    config = {
        "auxiliary": {},
        "model": {"provider": "openrouter", "default": "qwen/qwen3"},
        "kanban": {"auto_decompose": True},
    }
    diags = kd.compute_task_diagnostics(_triage_task(), [], [], config=config)
    assert [d for d in diags if d.kind == "triage_aux_unavailable"] == []


def test_triage_aux_unavailable_silent_when_decomposer_explicit():
    """User explicitly configured decomposer → no warning, even without main."""
    config = {
        "auxiliary": {
            "kanban_decomposer": {"provider": "openrouter", "model": "qwen/qwen3"},
        },
        "kanban": {"auto_decompose": True},
    }
    diags = kd.compute_task_diagnostics(_triage_task(), [], [], config=config)
    assert [d for d in diags if d.kind == "triage_aux_unavailable"] == []


def test_triage_aux_unavailable_fires_auto_decompose_on_no_fallback():
    """auto_decompose=True, no decomposer, no main model → warn about decomposer."""
    config = {
        "auxiliary": {},
        "kanban": {"auto_decompose": True},
    }
    diags = kd.compute_task_diagnostics(_triage_task(), [], [], config=config)
    triage = [d for d in diags if d.kind == "triage_aux_unavailable"]
    assert len(triage) == 1
    d = triage[0]
    assert d.severity == "warning"
    assert "decomposer" in d.title.lower()
    assert d.data["auto_decompose"] is True
    assert d.data["primary_slot"] == "auxiliary.kanban_decomposer"
    suggested = [a for a in d.actions if a.suggested]
    assert suggested
    assert "auxiliary.kanban_decomposer" in suggested[0].payload["command"]


def test_triage_aux_unavailable_fires_auto_decompose_off_points_at_specifier():
    """auto_decompose=False → primary is specifier, not decomposer."""
    config = {
        "auxiliary": {},
        "kanban": {"auto_decompose": False},
    }
    diags = kd.compute_task_diagnostics(_triage_task(), [], [], config=config)
    triage = [d for d in diags if d.kind == "triage_aux_unavailable"]
    assert len(triage) == 1
    d = triage[0]
    assert "specifier" in d.title.lower()
    assert d.data["auto_decompose"] is False
    assert d.data["primary_slot"] == "auxiliary.triage_specifier"
    # And it should offer the manual specify command as an action
    labels = [a.label for a in d.actions]
    assert any("hermes kanban specify" in l for l in labels)


def test_triage_aux_unavailable_skips_non_triage_tasks():
    config = {"auxiliary": {}, "kanban": {"auto_decompose": True}}
    task = _task(status="todo")
    diags = kd.compute_task_diagnostics(task, [], [], config=config)
    assert [d for d in diags if d.kind == "triage_aux_unavailable"] == []


def test_triage_aux_status_recognises_auto_default_as_not_explicit():
    """Default `provider: auto` with empty fields → not 'explicit'."""
    status = kd.triage_aux_status({
        "auxiliary": {
            "kanban_decomposer": {"provider": "auto", "model": ""},
        },
        "kanban": {},
    })
    assert status is not None
    assert status["decomposer_explicit"] is False


def test_triage_aux_status_recognises_explicit_model_only():
    """Even with provider=auto, a non-empty model counts as explicit."""
    status = kd.triage_aux_status({
        "auxiliary": {
            "kanban_decomposer": {"provider": "auto", "model": "qwen/qwen3"},
        },
        "kanban": {},
    })
    assert status is not None
    assert status["decomposer_explicit"] is True


def test_config_from_runtime_config_carries_aux_and_model():
    cfg = kd.config_from_runtime_config({
        "kanban": {"failure_limit": 5, "auto_decompose": False},
        "auxiliary": {"kanban_decomposer": {"provider": "openrouter"}},
        "model": {"provider": "openrouter", "default": "qwen/qwen3"},
    })
    assert cfg["failure_threshold"] == 5
    assert cfg["kanban"]["auto_decompose"] is False
    assert cfg["auxiliary"]["kanban_decomposer"]["provider"] == "openrouter"
    assert cfg["model"]["default"] == "qwen/qwen3"


def test_config_from_runtime_config_handles_empty_input():
    assert kd.config_from_runtime_config(None) == {}
    assert kd.config_from_runtime_config({}) == {}


def test_severity_at_or_above_uses_threshold_semantics():
    assert kd.severity_at_or_above("warning", "warning") is True
    assert kd.severity_at_or_above("error", "warning") is True
    assert kd.severity_at_or_above("critical", "warning") is True
    assert kd.severity_at_or_above("critical", "error") is True
    assert kd.severity_at_or_above("warning", "error") is False
    assert kd.severity_at_or_above("error", "critical") is False
    assert kd.severity_at_or_above("mystery", "warning") is False
    assert kd.severity_at_or_above("warning", None) is True


# ---------------------------------------------------------------------------
# Board-level guardrails (Packet 7)
#
# Fleet-scoped orchestration/config drift signals. Each rule gets a fires +
# a quiet case; a final test asserts a known-good lab state is completely
# silent (the "avoid noise" requirement).
# ---------------------------------------------------------------------------


def _kinds(diags):
    return {d.kind for d in diags}


def _kanban_config(**kanban):
    return {"kanban": kanban}


# --- #1 missing_profile_description ---------------------------------------


def test_board_missing_profile_description_fires():
    tasks = [_task(id="t_a", assignee="builder1", status="ready")]
    profiles = [{"name": "builder1", "description": ""}]
    diags = kd.compute_board_diagnostics(tasks, profiles=profiles, now=1000)
    d = [x for x in diags if x.kind == "missing_profile_description"]
    assert len(d) == 1
    assert d[0].data["profiles"] == ["builder1"]
    assert d[0].severity == "warning"


def test_board_missing_profile_description_quiet_when_described():
    tasks = [_task(id="t_a", assignee="builder1", status="ready")]
    profiles = [{"name": "builder1", "description": "Builds React frontends."}]
    diags = kd.compute_board_diagnostics(tasks, profiles=profiles, now=1000)
    assert "missing_profile_description" not in _kinds(diags)


def test_board_missing_profile_description_skips_default_and_no_roster():
    # ``default`` profile legitimately has no description.
    tasks = [_task(id="t_a", assignee="default", status="ready")]
    profiles = [{"name": "default", "description": ""}]
    diags = kd.compute_board_diagnostics(tasks, profiles=profiles, now=1000)
    assert "missing_profile_description" not in _kinds(diags)
    # No roster supplied → rule stays silent (can't prove anything).
    diags = kd.compute_board_diagnostics(tasks, profiles=None, now=1000)
    assert "missing_profile_description" not in _kinds(diags)


# --- #2 unknown_assignee ---------------------------------------------------


def test_board_unknown_assignee_fires():
    tasks = [
        _task(id="t_a", assignee="typoo", status="ready"),
        _task(id="t_b", assignee="typoo", status="running"),
        _task(id="t_c", assignee="real", status="ready"),
    ]
    profiles = [{"name": "real", "description": "x"}]
    diags = kd.compute_board_diagnostics(tasks, profiles=profiles, now=1000)
    d = [x for x in diags if x.kind == "unknown_assignee"]
    assert len(d) == 1
    assert d[0].severity == "error"
    assert d[0].data["assignees"] == ["typoo"]
    assert d[0].count == 2  # two active cards on the dead assignee


def test_board_unknown_assignee_quiet_when_all_known():
    tasks = [_task(id="t_a", assignee="real", status="ready")]
    profiles = [{"name": "real", "description": "x"}]
    diags = kd.compute_board_diagnostics(tasks, profiles=profiles, now=1000)
    assert "unknown_assignee" not in _kinds(diags)


def test_board_unknown_assignee_ignores_terminal_cards():
    tasks = [_task(id="t_a", assignee="ghost", status="done")]
    profiles = [{"name": "real", "description": "x"}]
    diags = kd.compute_board_diagnostics(tasks, profiles=profiles, now=1000)
    assert "unknown_assignee" not in _kinds(diags)


# --- #3 default_assignee_is_orchestrator -----------------------------------


def test_board_default_assignee_literal_default_fires():
    cfg = _kanban_config(default_assignee="default")
    diags = kd.compute_board_diagnostics([], config=cfg, now=1000)
    d = [x for x in diags if x.kind == "default_assignee_is_orchestrator"]
    assert len(d) == 1


def test_board_default_assignee_equals_orchestrator_fires():
    cfg = _kanban_config(default_assignee="boss", orchestrator_profile="boss")
    diags = kd.compute_board_diagnostics([], config=cfg, now=1000)
    assert "default_assignee_is_orchestrator" in _kinds(diags)


def test_board_default_assignee_quiet_when_empty_or_approved_or_specialist():
    # Shipped empty default — quiet.
    assert "default_assignee_is_orchestrator" not in _kinds(
        kd.compute_board_diagnostics(
            [], config=_kanban_config(default_assignee=""), now=1
        )
    )
    # Explicit opt-in — quiet.
    cfg = _kanban_config(default_assignee="default", default_assignee_approved=True)
    assert "default_assignee_is_orchestrator" not in _kinds(
        kd.compute_board_diagnostics([], config=cfg, now=1)
    )
    # Points at a real builder, not the orchestrator — quiet.
    cfg = _kanban_config(default_assignee="builder1", orchestrator_profile="boss")
    assert "default_assignee_is_orchestrator" not in _kinds(
        kd.compute_board_diagnostics([], config=cfg, now=1)
    )


# --- #4 supervisor_missing_runtime_contract --------------------------------


def test_board_supervisor_missing_runtime_contract_fires():
    tasks = [_task(id="t_a", assignee="claudebuilder", status="running")]
    profiles = [{"name": "claudebuilder", "description": "Builds stuff well."}]
    diags = kd.compute_board_diagnostics(tasks, profiles=profiles, now=1000)
    d = [x for x in diags if x.kind == "supervisor_missing_runtime_contract"]
    assert len(d) == 1
    assert d[0].data["profiles"] == ["claudebuilder"]


def test_board_supervisor_quiet_when_contract_documented():
    tasks = [_task(id="t_a", assignee="claudebuilder", status="running")]
    profiles = [
        {
            "name": "claudebuilder",
            "description": "Supervisor that launches an external Claude Code runtime via run-cli.",
        }
    ]
    diags = kd.compute_board_diagnostics(tasks, profiles=profiles, now=1000)
    assert "supervisor_missing_runtime_contract" not in _kinds(diags)


def test_board_supervisor_quiet_when_not_active():
    # Supervisor profile exists but isn't assigned to any active card.
    tasks = [_task(id="t_a", assignee="real", status="ready")]
    profiles = [
        {"name": "real", "description": "x"},
        {"name": "claudebuilder", "description": ""},
    ]
    diags = kd.compute_board_diagnostics(tasks, profiles=profiles, now=1000)
    assert "supervisor_missing_runtime_contract" not in _kinds(diags)


# --- #5 decomposer_unavailable ---------------------------------------------


def test_board_decomposer_unavailable_fires():
    cfg = {"auxiliary": {}, "kanban": {"auto_decompose": True}}
    diags = kd.compute_board_diagnostics([], config=cfg, now=1000)
    assert "decomposer_unavailable" in _kinds(diags)


def test_board_decomposer_quiet_with_main_model():
    cfg = {
        "auxiliary": {},
        "kanban": {"auto_decompose": True},
        "model": {"provider": "openrouter", "default": "qwen/qwen3"},
    }
    diags = kd.compute_board_diagnostics([], config=cfg, now=1000)
    assert "decomposer_unavailable" not in _kinds(diags)


def test_board_decomposer_quiet_when_auto_decompose_off():
    cfg = {"auxiliary": {}, "kanban": {"auto_decompose": False}}
    diags = kd.compute_board_diagnostics([], config=cfg, now=1000)
    assert "decomposer_unavailable" not in _kinds(diags)


# --- #6 loop_card_missing_guardrails ---------------------------------------


def test_board_loop_card_missing_guardrails_fires():
    tasks = [
        _task(
            id="t_loop",
            status="ready",
            assignee="w",
            title="Monitor the deploy queue continuously",
            body="Keep watching and react to failures.",
            max_runtime_seconds=None,
        )
    ]
    diags = kd.compute_board_diagnostics(tasks, now=1000)
    d = [x for x in diags if x.kind == "loop_card_missing_guardrails"]
    assert len(d) == 1
    missing = d[0].data["cards"][0]["missing"]
    assert "verifier" in missing
    assert "stop-condition" in missing
    assert "max-time" in missing


def test_board_loop_card_quiet_when_guardrails_present():
    tasks = [
        _task(
            id="t_loop",
            status="ready",
            assignee="w",
            title="Monitor the deploy queue continuously",
            body=(
                "verifier: qa-lane checks each cycle. stop condition: queue empty "
                "for 3 cycles. Bounded by max_runtime cap."
            ),
            max_runtime_seconds=900,
        )
    ]
    diags = kd.compute_board_diagnostics(tasks, now=1000)
    assert "loop_card_missing_guardrails" not in _kinds(diags)


def test_board_loop_card_quiet_for_non_loop_card():
    tasks = [
        _task(
            id="t_plain",
            status="ready",
            assignee="w",
            title="Fix the login button colour",
            body="Change it to blue.",
        )
    ]
    diags = kd.compute_board_diagnostics(tasks, now=1000)
    assert "loop_card_missing_guardrails" not in _kinds(diags)


def test_board_loop_card_max_time_satisfied_by_column():
    # max_runtime_seconds set on the row satisfies the max-time guardrail even
    # if the body doesn't mention it.
    tasks = [
        _task(
            id="t_loop",
            status="ready",
            assignee="w",
            title="Autonomous watcher",
            body="verifier lane checks. stop condition: done.",
            max_runtime_seconds=600,
        )
    ]
    diags = kd.compute_board_diagnostics(tasks, now=1000)
    assert "loop_card_missing_guardrails" not in _kinds(diags)


def test_board_loop_root_quiet_once_decomposed():
    # Packet 9: a loop root/design card whose text is loop-shaped but lacks
    # explicit guardrails must NOT fire once it has fanned out into children —
    # the guardrails then live in the loop-engineering child graph.
    tasks = [
        _task(
            id="t_loop_root",
            status="scheduled",
            assignee=None,
            title="ROOT: run the orchestration loop until the backlog is clear",
            body="Autonomous loop over the packet backlog.",
            max_runtime_seconds=None,
        )
    ]
    # Without links → still fires (pre-suppression behavior preserved).
    fires = kd.compute_board_diagnostics(tasks, now=1000)
    assert "loop_card_missing_guardrails" in _kinds(fires)
    # With children (decomposed) → suppressed.
    links_by_task = {"t_loop_root": {"children": ["t_design", "t_pkt"], "parents": []}}
    quiet = kd.compute_board_diagnostics(
        tasks,
        now=1000,
        links_by_task=links_by_task,
    )
    assert "loop_card_missing_guardrails" not in _kinds(quiet)


def test_board_loop_leaf_still_fires_with_no_children():
    # A loop-shaped card that has NOT been decomposed still fires even when a
    # link map is supplied (empty children).
    tasks = [
        _task(
            id="t_loop_leaf",
            status="ready",
            assignee="w",
            title="Monitor the deploy queue continuously",
            body="Keep watching and react to failures.",
            max_runtime_seconds=None,
        )
    ]
    links_by_task = {"t_loop_leaf": {"children": [], "parents": []}}
    diags = kd.compute_board_diagnostics(
        tasks,
        now=1000,
        links_by_task=links_by_task,
    )
    assert "loop_card_missing_guardrails" in _kinds(diags)


# --- #7 review_required_no_gate --------------------------------------------


def test_board_review_required_no_gate_fires():
    tasks = [_task(id="t_rev", status="blocked", assignee="w")]
    events_by_task = {
        "t_rev": [_event("blocked", ts=100, reason="review-required: needs a gate")]
    }
    links_by_task = {"t_rev": {"children": [], "parents": []}}
    diags = kd.compute_board_diagnostics(
        tasks,
        now=1000,
        events_by_task=events_by_task,
        links_by_task=links_by_task,
    )
    d = [x for x in diags if x.kind == "review_required_no_gate"]
    assert len(d) == 1
    assert d[0].data["task_ids"] == ["t_rev"]


def test_board_review_required_quiet_when_linked():
    tasks = [_task(id="t_rev", status="blocked", assignee="w")]
    events_by_task = {"t_rev": [_event("blocked", ts=100, reason="review-required: x")]}
    links_by_task = {"t_rev": {"children": ["t_gate"], "parents": []}}
    diags = kd.compute_board_diagnostics(
        tasks,
        now=1000,
        events_by_task=events_by_task,
        links_by_task=links_by_task,
    )
    assert "review_required_no_gate" not in _kinds(diags)


def test_board_review_required_quiet_without_context():
    # No event/link maps → rule stays silent.
    tasks = [_task(id="t_rev", status="blocked", assignee="w")]
    diags = kd.compute_board_diagnostics(tasks, now=1000)
    assert "review_required_no_gate" not in _kinds(diags)


def test_board_review_required_quiet_for_non_review_block():
    tasks = [_task(id="t_dep", status="blocked", assignee="w")]
    events_by_task = {
        "t_dep": [_event("blocked", ts=100, reason="waiting on upstream API")]
    }
    links_by_task = {"t_dep": {"children": [], "parents": []}}
    diags = kd.compute_board_diagnostics(
        tasks,
        now=1000,
        events_by_task=events_by_task,
        links_by_task=links_by_task,
    )
    assert "review_required_no_gate" not in _kinds(diags)


# --- known-good lab state is completely quiet ------------------------------


def test_board_known_good_lab_state_is_quiet():
    """A clean single-profile lab board with a main model, no loop cards,
    and an empty default_assignee should produce ZERO board diagnostics."""
    tasks = [
        _task(
            id="t_a",
            assignee="default",
            status="ready",
            title="Write a script",
            body="A normal one-shot task.",
        ),
        _task(
            id="t_b",
            assignee="worker",
            status="running",
            title="Build a page",
            body="Static build.",
        ),
    ]
    profiles = [
        {"name": "default", "description": ""},
        {"name": "worker", "description": "General builder."},
    ]
    config = {
        "auxiliary": {},
        "kanban": {"auto_decompose": True, "default_assignee": ""},
        "model": {"provider": "openrouter", "default": "qwen/qwen3"},
    }
    diags = kd.compute_board_diagnostics(
        tasks,
        profiles=profiles,
        config=config,
        now=1000,
        events_by_task={"t_a": [], "t_b": []},
        links_by_task={},
    )
    assert diags == [], _kinds(diags)


def test_board_broken_rule_is_isolated(monkeypatch):
    """A crashing board rule must not take down the whole compute call."""

    def _bad(tasks, profiles_map, config, now):
        raise RuntimeError("synthetic board rule bug")

    monkeypatch.setattr(kd, "_BOARD_RULES", [_bad] + kd._BOARD_RULES)
    cfg = _kanban_config(default_assignee="default")
    diags = kd.compute_board_diagnostics([], config=cfg, now=1000)
    # The good rule still fires despite the broken one.
    assert "default_assignee_is_orchestrator" in _kinds(diags)


# ---------------------------------------------------------------------------
# Integration — the real `hermes kanban diagnostics` CLI path builds the
# link map. Regression for the Packet 9 continuation defect: the CLI only
# built links_by_task for blocked cards, so a decomposed loop root sitting
# in scheduled/ready/todo still fired loop_card_missing_guardrails because
# rule #6's suppression never saw its children.
# ---------------------------------------------------------------------------


def _board_diag_kinds_via_cli(capsys) -> list[str]:
    """Run `_cmd_diagnostics --json` and return the board-scope diag kinds."""
    import argparse
    import json as _json

    from hermes_cli import kanban

    rc = kanban._cmd_diagnostics(
        argparse.Namespace(task=None, severity=None, json=True)
    )
    assert rc == 0
    out = _json.loads(capsys.readouterr().out)
    kinds: list[str] = []
    for entry in out:
        if entry.get("scope") == "board":
            kinds.extend(d["kind"] for d in entry.get("diagnostics", []))
    return kinds


def test_cli_loop_root_scheduled_with_child_suppressed(kanban_home, capsys):
    conn = kb.connect()
    try:
        root = kb.create_task(
            conn,
            title="ROOT: run the orchestration loop until the backlog is clear",
            body="Autonomous loop over the packet backlog.",
            assignee="w",
        )
        child = kb.create_task(conn, title="packet 1", assignee="w", created_by="w")
        kb.link_tasks(conn, root, child)
        # Park the loop root in scheduled — the status the CLI used to skip.
        with kb.write_txn(conn):
            conn.execute("UPDATE tasks SET status = 'scheduled' WHERE id = ?", (root,))
    finally:
        conn.close()

    kinds = _board_diag_kinds_via_cli(capsys)
    # Decomposed loop root (has a child) must NOT fire through the CLI path.
    assert "loop_card_missing_guardrails" not in kinds, kinds


def test_cli_loop_root_scheduled_no_child_still_fires(kanban_home, capsys):
    # Guard the other direction: an undecomposed loop root still warns, so the
    # fix suppresses only the false positive, not the real signal.
    conn = kb.connect()
    try:
        root = kb.create_task(
            conn,
            title="ROOT: run the orchestration loop until the backlog is clear",
            body="Autonomous loop over the packet backlog.",
            assignee="w",
        )
        with kb.write_txn(conn):
            conn.execute("UPDATE tasks SET status = 'scheduled' WHERE id = ?", (root,))
    finally:
        conn.close()

    kinds = _board_diag_kinds_via_cli(capsys)
    assert "loop_card_missing_guardrails" in kinds, kinds
