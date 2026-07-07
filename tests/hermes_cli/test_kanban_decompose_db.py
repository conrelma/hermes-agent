"""Tests for kb.decompose_triage_task — the DB-layer atomic fan-out
from the triage column. LLM-free by design.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


def _create_triage(conn, title="rough idea", body=None, assignee=None, tenant=None):
    return kb.create_task(
        conn,
        title=title,
        body=body,
        assignee=assignee,
        tenant=tenant,
        triage=True,
    )


def test_decompose_creates_children_and_promotes_root(kanban_home):
    with kb.connect() as conn:
        tid = _create_triage(conn, title="ship a feature")
        assert kb.get_task(conn, tid).status == "triage"

    children = [
        {
            "title": "research",
            "body": "look at prior art",
            "assignee": "researcher",
            "parents": [],
        },
        {
            "title": "build it",
            "body": "write code",
            "assignee": "engineer",
            "parents": [0],
        },
    ]
    with kb.connect() as conn:
        child_ids = kb.decompose_triage_task(
            conn,
            tid,
            root_assignee="orchestrator",
            children=children,
            author="decomposer",
        )
    assert child_ids is not None
    assert len(child_ids) == 2

    with kb.connect() as conn:
        root = kb.get_task(conn, tid)
        c0 = kb.get_task(conn, child_ids[0])
        c1 = kb.get_task(conn, child_ids[1])

    # Root flipped to todo with orchestrator assignee, gated by children.
    assert root.status == "todo"
    assert root.assignee == "orchestrator"
    # First child has no internal parents → ready on recompute_ready.
    assert c0.status == "ready"
    assert c0.assignee == "researcher"
    # Second child has parents=[0] → stays in todo until c0 completes.
    assert c1.status == "todo"
    assert c1.assignee == "engineer"


def test_decompose_returns_none_when_task_missing(kanban_home):
    with kb.connect() as conn:
        result = kb.decompose_triage_task(
            conn,
            "nonexistent",
            root_assignee="orch",
            children=[{"title": "x"}],
            author="me",
        )
    assert result is None


def test_decompose_returns_none_when_task_not_in_triage(kanban_home):
    with kb.connect() as conn:
        tid = kb.create_task(conn, title="already a real task")  # not triage
        result = kb.decompose_triage_task(
            conn,
            tid,
            root_assignee="orch",
            children=[{"title": "x"}],
            author="me",
        )
    assert result is None


def test_decompose_empty_children_returns_none(kanban_home):
    with kb.connect() as conn:
        tid = _create_triage(conn)
        result = kb.decompose_triage_task(
            conn,
            tid,
            root_assignee="orch",
            children=[],
            author="me",
        )
    assert result is None


def test_decompose_rejects_self_parent(kanban_home):
    with kb.connect() as conn:
        tid = _create_triage(conn)
        with pytest.raises(ValueError, match="cannot list itself"):
            kb.decompose_triage_task(
                conn,
                tid,
                root_assignee="orch",
                children=[{"title": "x", "parents": [0]}],
                author="me",
            )


def test_decompose_rejects_out_of_range_parent(kanban_home):
    with kb.connect() as conn:
        tid = _create_triage(conn)
        with pytest.raises(ValueError, match="not a valid index"):
            kb.decompose_triage_task(
                conn,
                tid,
                root_assignee="orch",
                children=[{"title": "x", "parents": [5]}],
                author="me",
            )


def test_decompose_rejects_cyclic_parents(kanban_home):
    with kb.connect() as conn:
        tid = _create_triage(conn)
        with pytest.raises(ValueError, match="cyclic dependency"):
            kb.decompose_triage_task(
                conn,
                tid,
                root_assignee="orch",
                children=[
                    {"title": "A", "parents": [1]},
                    {"title": "B", "parents": [0]},
                ],
                author="me",
            )


def test_decompose_records_audit_comment_and_event(kanban_home):
    with kb.connect() as conn:
        tid = _create_triage(conn)
        child_ids = kb.decompose_triage_task(
            conn,
            tid,
            root_assignee="orch",
            children=[{"title": "task A", "assignee": "researcher"}],
            author="alice",
        )
    assert child_ids is not None

    with kb.connect() as conn:
        comments = kb.list_comments(conn, tid)
        events = kb.list_events(conn, tid)

    assert any("Decomposed into" in (c.body or "") for c in comments)
    assert any(ev.kind == "decomposed" for ev in events)


def test_decompose_children_inherit_dir_workspace(kanban_home):
    """Fan-out children inherit the root's dir workspace, not scratch."""
    proj = "/home/teknium/myproject"
    with kb.connect() as conn:
        tid = kb.create_task(
            conn,
            title="codegen root",
            assignee="worker",
            workspace_kind="dir",
            workspace_path=proj,
            triage=True,
        )
        child_ids = kb.decompose_triage_task(
            conn,
            tid,
            root_assignee="orchestrator",
            children=[{"title": "part A"}, {"title": "part B", "parents": [0]}],
            author="decomposer",
        )
    assert child_ids and len(child_ids) == 2
    with kb.connect() as conn:
        for cid in child_ids:
            t = kb.get_task(conn, cid)
            assert t.workspace_kind == "dir"
            assert t.workspace_path == proj


def test_decompose_children_stay_scratch_when_root_scratch(kanban_home):
    """No regression: a scratch root still fans out into scratch children."""
    with kb.connect() as conn:
        tid = kb.create_task(
            conn,
            title="scratch root",
            assignee="worker",
            workspace_kind="scratch",
            triage=True,
        )
        child_ids = kb.decompose_triage_task(
            conn,
            tid,
            root_assignee="orchestrator",
            children=[{"title": "s1"}],
            author="decomposer",
        )
    with kb.connect() as conn:
        t = kb.get_task(conn, child_ids[0])
    assert t.workspace_kind == "scratch"
    assert t.workspace_path is None


def test_decompose_per_child_workspace_override(kanban_home):
    """An explicit per-child workspace beats inheritance."""
    proj = "/home/teknium/myproject"
    with kb.connect() as conn:
        tid = kb.create_task(
            conn,
            title="root",
            assignee="worker",
            workspace_kind="dir",
            workspace_path=proj,
            triage=True,
        )
        child_ids = kb.decompose_triage_task(
            conn,
            tid,
            root_assignee="orchestrator",
            children=[
                {
                    "title": "override",
                    "workspace_kind": "dir",
                    "workspace_path": "/other/repo",
                },
                {"title": "inherit"},
            ],
            author="decomposer",
        )
    with kb.connect() as conn:
        over = kb.get_task(conn, child_ids[0])
        inh = kb.get_task(conn, child_ids[1])
    assert over.workspace_path == "/other/repo"
    assert inh.workspace_path == proj


# --------------------------------------------------------------------------
# Packet 5: hard gate fields on decomposed children.
# --------------------------------------------------------------------------


def test_decompose_child_hard_fields_persist(kanban_home):
    """Allowed hard gate fields survive decomposition into the child row."""
    with kb.connect() as conn:
        tid = _create_triage(conn, title="gate graph")
        child_ids = kb.decompose_triage_task(
            conn,
            tid,
            root_assignee="orchestrator",
            children=[
                {
                    "title": "Build: implement",
                    "body": "do the work",
                    "assignee": "engineer",
                    "skills": ["github-code-review"],
                    "max_runtime_seconds": 1800,
                    "max_retries": 2,
                    "goal_mode": True,
                    "goal_max_turns": 5,
                    "idempotency_key": "gate:build:v1",
                },
            ],
            author="decomposer",
        )
    assert child_ids and len(child_ids) == 1
    with kb.connect() as conn:
        c = kb.get_task(conn, child_ids[0])
    assert c.skills == ["github-code-review"]
    assert c.max_runtime_seconds == 1800
    assert c.max_retries == 2
    assert c.goal_mode is True
    assert c.goal_max_turns == 5
    assert c.idempotency_key == "gate:build:v1"


def test_decompose_child_moa_synthesis_appends_body_marker(kanban_home):
    """moa_synthesis_required stamps the canonical synthesis gate into the body."""
    with kb.connect() as conn:
        tid = _create_triage(conn)
        child_ids = kb.decompose_triage_task(
            conn,
            tid,
            root_assignee="orch",
            children=[
                {
                    "title": "Synthesize",
                    "body": "merge outputs",
                    "moa_synthesis_required": True,
                }
            ],
            author="decomposer",
        )
    with kb.connect() as conn:
        c = kb.get_task(conn, child_ids[0])
    assert kb.task_requires_moa_synthesis(c)
    assert "MoA synthesis gate" in (c.body or "")


def test_decompose_child_skills_string_coerced(kanban_home):
    """A bare-string skill is coerced to a single-element list, not split."""
    with kb.connect() as conn:
        tid = _create_triage(conn)
        child_ids = kb.decompose_triage_task(
            conn,
            tid,
            root_assignee="orch",
            children=[{"title": "x", "skills": "translation"}],
            author="decomposer",
        )
    with kb.connect() as conn:
        c = kb.get_task(conn, child_ids[0])
    assert c.skills == ["translation"]


def test_decompose_child_unknown_and_unsafe_fields_stripped(kanban_home):
    """Unknown keys are ignored; a known field still lands; graph owns status."""
    with kb.connect() as conn:
        tid = _create_triage(conn)
        child_ids = kb.decompose_triage_task(
            conn,
            tid,
            root_assignee="orch",
            children=[
                {
                    "title": "x",
                    "max_retries": 3,
                    # None of these are in the allow-list — must be dropped:
                    "initial_status": "running",
                    "model_override": "gpt-4",
                    "created_by": "attacker",
                    "priority": 99,
                    "evil": "'; DROP TABLE tasks; --",
                }
            ],
            author="decomposer",
        )
    assert child_ids and len(child_ids) == 1
    with kb.connect() as conn:
        c = kb.get_task(conn, child_ids[0])
    # The allow-listed field survived.
    assert c.max_retries == 3
    # Status is graph-driven (parent-free -> ready), NOT the injected value.
    assert c.status == "ready"
    # Non-allow-listed fields never reached the row.
    assert c.model_override is None
    assert c.created_by == "decomposer"
    assert c.priority == 0
    # Table still intact (the SQL-injection string is inert — parameterised).
    with kb.connect() as conn:
        assert kb.get_task(conn, tid) is not None


def test_decompose_child_rejects_negative_runtime_cap(kanban_home):
    """A malformed safety cap fails closed and leaves the root untouched."""
    with kb.connect() as conn:
        tid = _create_triage(conn)
        with pytest.raises(ValueError, match="max_runtime_seconds must be >= 0"):
            kb.decompose_triage_task(
                conn,
                tid,
                root_assignee="orch",
                children=[{"title": "x", "max_runtime_seconds": -5}],
                author="decomposer",
            )
    # Fail-closed: no partial write, root stays in triage.
    with kb.connect() as conn:
        assert kb.get_task(conn, tid).status == "triage"


def test_decompose_child_rejects_toolset_as_skill(kanban_home):
    """A toolset name in skills is rejected the same way create_task rejects it."""
    with kb.connect() as conn:
        tid = _create_triage(conn)
        with pytest.raises(ValueError, match="toolset name"):
            kb.decompose_triage_task(
                conn,
                tid,
                root_assignee="orch",
                children=[{"title": "x", "skills": ["web"]}],
                author="decomposer",
            )
    with kb.connect() as conn:
        assert kb.get_task(conn, tid).status == "triage"


def test_decompose_old_minimal_output_still_works(kanban_home):
    """Backward compat: a child dict with no hard fields defaults them all to None."""
    with kb.connect() as conn:
        tid = _create_triage(conn)
        child_ids = kb.decompose_triage_task(
            conn,
            tid,
            root_assignee="orch",
            children=[{"title": "just a title"}],
            author="decomposer",
        )
    with kb.connect() as conn:
        c = kb.get_task(conn, child_ids[0])
    assert c.skills is None
    assert c.max_runtime_seconds is None
    assert c.max_retries is None
    assert c.goal_mode is False
    assert c.goal_max_turns is None
    assert c.idempotency_key is None


def test_decompose_child_boolean_field_rejects_string_false(kanban_home):
    """A string 'false' for a boolean gate field fails closed, not truthy True.

    ``bool("false")`` is ``True`` — the old coercion would silently *enable* a
    gate the caller tried to turn off. Reject instead, leaving the root untouched.
    """
    for field in ("goal_mode", "moa_synthesis_required"):
        with kb.connect() as conn:
            tid = _create_triage(conn)
            with pytest.raises(ValueError, match=f"{field} must be a boolean"):
                kb.decompose_triage_task(
                    conn,
                    tid,
                    root_assignee="orch",
                    children=[{"title": "x", field: "false"}],
                    author="decomposer",
                )
        with kb.connect() as conn:
            assert kb.get_task(conn, tid).status == "triage"


def test_decompose_child_integer_field_rejects_boolean(kanban_home):
    """A Python bool for an integer cap is rejected, not coerced to 1/0.

    ``bool`` is an ``int`` subclass, so ``int(True)`` is ``1`` — a boolean must
    not silently become a nonsense runtime/retry/turn cap.
    """
    for field in ("max_runtime_seconds", "max_retries", "goal_max_turns"):
        with kb.connect() as conn:
            tid = _create_triage(conn)
            with pytest.raises(
                ValueError, match=f"{field} must be an integer, not a boolean"
            ):
                kb.decompose_triage_task(
                    conn,
                    tid,
                    root_assignee="orch",
                    children=[{"title": "x", field: True}],
                    author="decomposer",
                )
        with kb.connect() as conn:
            assert kb.get_task(conn, tid).status == "triage"
