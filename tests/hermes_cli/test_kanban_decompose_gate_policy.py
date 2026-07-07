"""Packet 4 — gate-aware decomposer policy tests.

Two kinds of proof, since the auxiliary LLM is mocked (no network):

1. Deterministic prompt/policy assertions — the decomposer's system prompt
   actually teaches "choose the gate graph FIRST, then assign lanes", the
   seven standard gate graphs, and the assignee policy. This is what steers
   the real LLM in production.

2. Gate-graph shape tests — feed a policy-conforming decomposition (the
   representative graph for each canonical example) through the real
   decomposer + DB layer and assert it faithfully builds the intended
   plan/build/review/QA/verify/loop graph: right cards, real builder lanes,
   correct parallel/serial topology. A reusable policy validator
   (``_assert_gate_policy``) encodes the policy and runs on each example.

Together: (1) proves the guidance exists; (2) proves the plumbing emits the
intended graph from a conforming response and that each canonical example is
policy-clean.
"""

from __future__ import annotations

import json as jsonlib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_decompose as decomp


# --- Real Kanban assignees (per Packet 4). No invented planner/reviewer/qa. ---
_BUILDER_LANES = (
    "claudebuilder",
    "agybuilder",
    "codexbuilder",
    "kimibuilder",
    "glmbuilder",
)
_ROSTER = ("default", *_BUILDER_LANES, "iris", "mikilocal")

# Gates that are code build / code review work: must never land on the
# controller (`default`) or on personal-assistant / local lanes.
_IMPL_GATES = {"build", "review", "review/land", "qa", "plan", "plan/design", "design"}
_CODE_GATES = {"build", "review", "review/land"}
_NON_CODE_LANES = {"iris", "mikilocal"}
_TERMINAL_GATES = {"review/land", "controller"}


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


def _fake_aux_response(content: str):
    resp = MagicMock()
    resp.choices = [MagicMock()]
    resp.choices[0].message.content = content
    return resp


def _patch_aux_client(content: str, *, model: str = "test-model"):
    client = MagicMock()
    client.chat.completions.create = MagicMock(return_value=_fake_aux_response(content))
    return patch(
        "agent.auxiliary_client.get_text_auxiliary_client",
        return_value=(client, model),
    )


def _patch_extra_body():
    return patch("agent.auxiliary_client.get_auxiliary_extra_body", return_value={})


def _descr(name: str) -> str:
    """Roster descriptions so the decomposer's lane routing has something to
    match on (and so the assignee policy is grounded in descriptions)."""
    return {
        "default": "controller / decomposer / final acceptance; no implementation work",
        "claudebuilder": "Claude Code coding builder lane for build/review gates",
        "agybuilder": "agy (Gemini) coding builder lane",
        "codexbuilder": "Codex coding builder lane, strong independent reviewer",
        "kimibuilder": "Kimi coding builder lane",
        "glmbuilder": "GLM coding builder lane",
        "iris": "personal-assistant profile — email/calendar, not a code builder",
        "mikilocal": "local-desktop assistant on the Mac mini, not a code builder",
    }.get(name, f"desc for {name}")


def _patch_real_roster():
    profiles = [
        SimpleNamespace(
            name=n,
            is_default=(n == "default"),
            description=_descr(n),
            description_auto=False,
            model="m",
            provider="p",
            skill_count=1,
        )
        for n in _ROSTER
    ]
    return [
        patch("hermes_cli.profiles.list_profiles", return_value=profiles),
        patch("hermes_cli.profiles.profile_exists", side_effect=lambda x: x in _ROSTER),
        patch("hermes_cli.profiles.get_active_profile_name", return_value="default"),
        patch(
            "hermes_cli.kanban_decompose._load_config",
            return_value={
                "kanban": {
                    "orchestrator_profile": "default",
                    "default_assignee": "default",
                }
            },
        ),
    ]


def _run_decompose(tid: str, tasks: list[dict]):
    payload = jsonlib.dumps({"fanout": True, "rationale": "gate graph", "tasks": tasks})
    patches = _patch_real_roster()
    for p in patches:
        p.start()
    try:
        with _patch_aux_client(payload), _patch_extra_body():
            return decomp.decompose_task(tid, author="me")
    finally:
        for p in patches:
            p.stop()


def _final_index(tasks: list[dict]) -> int:
    """Index of the terminal card: the one no other card depends on."""
    referenced: set[int] = set()
    for t in tasks:
        for p in t.get("parents", []):
            referenced.add(p)
    leaves = [i for i in range(len(tasks)) if i not in referenced]
    # A well-formed gate graph converges to a single terminal gate.
    assert leaves, "no terminal card"
    return leaves[-1]


def _assert_gate_policy(tasks: list[dict]) -> None:
    """The gate policy, as a runnable check on a decomposition payload."""
    for i, t in enumerate(tasks):
        gate = decomp.infer_gate(t["title"])
        assert gate is not None, f"card {i} title {t['title']!r} has no gate keyword"
        assignee = t["assignee"]
        # Real assignees only — never an invented planner/reviewer/qa profile.
        assert assignee in _ROSTER, f"card {i} assignee {assignee!r} not a real lane"
        # Controller (default) never does implementation/build/review/QA work.
        if gate in _IMPL_GATES:
            assert assignee != "default", (
                f"card {i} ({gate}) assigned to default controller"
            )
        # Code build/review never routed to PA / local lanes.
        if gate in _CODE_GATES:
            assert assignee not in _NON_CODE_LANES, (
                f"card {i} ({gate}) routed to non-code lane {assignee!r}"
            )
    # Graph converges to a review/land or controller terminal gate.
    terminal_gate = decomp.infer_gate(tasks[_final_index(tasks)]["title"])
    assert terminal_gate in _TERMINAL_GATES, (
        f"terminal gate {terminal_gate!r} is not a review/land or controller gate"
    )


def _statuses(child_ids: list[str]) -> dict[str, str]:
    with kb.connect() as conn:
        return {cid: kb.get_task(conn, cid).status for cid in child_ids}


def _assignees(child_ids: list[str]) -> list[str]:
    with kb.connect() as conn:
        return [kb.get_task(conn, cid).assignee for cid in child_ids]


# --------------------------------------------------------------------------- #
# 1. Deterministic prompt / policy assertions                                 #
# --------------------------------------------------------------------------- #


def test_prompt_teaches_gate_graph_first():
    p = decomp._SYSTEM_PROMPT.lower()
    assert "choose the gate graph first" in p
    # Assign lanes is an explicit second step.
    assert "step 2" in p and "runtime lane" in p


def test_prompt_lists_the_standard_gate_graphs():
    p = decomp._SYSTEM_PROMPT.lower()
    assert "build -> review/land" in p
    assert "plan/design -> build -> qa -> review/land" in p
    assert "build -> semantic validation -> review/land" in p
    assert "risk/plan -> build -> live verification -> review/land" in p
    assert "loop-design -> first loop-packet -> proof/review -> controller" in p
    assert "scout" in p and "controller decision" in p


def test_prompt_encodes_assignee_policy():
    p = decomp._SYSTEM_PROMPT.lower()
    # Real roster names only; don't invent role profiles.
    assert "only assignee names that appear in the roster" in p
    assert "do not invent" in p
    for role in ("planner", "reviewer", "qa", "verifier"):
        assert role in p  # named as forbidden invented profiles / gates
    # default is controller/acceptance, not an implementer.
    assert "controller" in p and "final acceptance" in p
    # code build/review not routed to PA / local lanes.
    assert "iris" in p and "mikilocal" in p
    # gate identity from title/dependency, not a special profile.
    assert "title" in p and "dependencies" in p


# --------------------------------------------------------------------------- #
# infer_gate unit checks                                                       #
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "title,expected",
    [
        ("Build: fix the bug", "build"),
        ("Review/land: merge it", "review/land"),
        ("Plan/design: diagnose the dashboard", "plan/design"),
        ("QA: browser test", "qa"),
        ("Risk/plan: assess DB maintenance", "risk/plan"),
        ("Live verification: check the running service", "live-verification"),
        ("Verify: the recorded outputs", "verify"),
        ("Loop-design: design the loop", "loop-design"),
        ("Loop-packet: first packet", "loop-packet"),
        ("Controller: decide next step", "controller"),
        ("Scout: investigate approach A", "scout"),
        ("something with no keyword at all", None),
    ],
)
def test_infer_gate(title, expected):
    assert decomp.infer_gate(title) == expected


# --------------------------------------------------------------------------- #
# 2. Gate-graph shape tests (mocked LLM, real DB)                             #
# --------------------------------------------------------------------------- #


def test_example1_bug_build_then_review(kanban_home):
    tasks = [
        {
            "title": "Build: fix auth token expiry off-by-one",
            "body": "b",
            "assignee": "claudebuilder",
            "parents": [],
        },
        {
            "title": "Review/land: review the fix and merge",
            "body": "r",
            "assignee": "codexbuilder",
            "parents": [0],
        },
    ]
    _assert_gate_policy(tasks)
    with kb.connect() as conn:
        tid = kb.create_task(conn, title="fix this bug", triage=True)

    outcome = _run_decompose(tid, tasks)
    assert outcome.ok, outcome.reason
    assert outcome.child_ids and len(outcome.child_ids) == 2

    st = _statuses(outcome.child_ids)
    assert st[outcome.child_ids[0]] == "ready"  # build runs now
    assert st[outcome.child_ids[1]] == "todo"  # review waits on build
    assert _assignees(outcome.child_ids) == ["claudebuilder", "codexbuilder"]


def test_example2_dashboard_plan_build_qa_review(kanban_home):
    tasks = [
        {
            "title": "Plan/design: diagnose dashboard slowness, design fix",
            "body": "p",
            "assignee": "claudebuilder",
            "parents": [],
        },
        {
            "title": "Build: implement the dashboard perf/correctness fix",
            "body": "b",
            "assignee": "claudebuilder",
            "parents": [0],
        },
        {
            "title": "QA: browser-test the dashboard end to end",
            "body": "q",
            "assignee": "codexbuilder",
            "parents": [1],
        },
        {
            "title": "Review/land: review and merge",
            "body": "r",
            "assignee": "glmbuilder",
            "parents": [2],
        },
    ]
    _assert_gate_policy(tasks)
    with kb.connect() as conn:
        tid = kb.create_task(conn, title="dashboard is slow and incorrect", triage=True)

    outcome = _run_decompose(tid, tasks)
    assert outcome.ok, outcome.reason
    assert len(outcome.child_ids) == 4
    gates = [decomp.infer_gate(t["title"]) for t in tasks]
    assert gates == ["plan/design", "build", "qa", "review/land"]
    st = _statuses(outcome.child_ids)
    # Only the plan card (no parents) is ready; the rest wait their gate.
    assert st[outcome.child_ids[0]] == "ready"
    assert [st[c] for c in outcome.child_ids[1:]] == ["todo", "todo", "todo"]


def test_example3_live_db_risk_build_verify_review(kanban_home):
    tasks = [
        {
            "title": "Risk/plan: assess live DB maintenance blast radius",
            "body": "p",
            "assignee": "claudebuilder",
            "parents": [],
        },
        {
            "title": "Build: write the watchdog + maintenance script",
            "body": "b",
            "assignee": "claudebuilder",
            "parents": [0],
        },
        {
            "title": "Live verification: check against the running service",
            "body": "v",
            "assignee": "codexbuilder",
            "parents": [1],
        },
        {
            "title": "Review/land: review and merge",
            "body": "r",
            "assignee": "glmbuilder",
            "parents": [2],
        },
    ]
    _assert_gate_policy(tasks)
    with kb.connect() as conn:
        tid = kb.create_task(conn, title="live DB maintenance watchdog", triage=True)

    outcome = _run_decompose(tid, tasks)
    assert outcome.ok, outcome.reason
    gates = [decomp.infer_gate(t["title"]) for t in tasks]
    assert gates == ["risk/plan", "build", "live-verification", "review/land"]
    # No code work landed on default / iris / mikilocal.
    assert set(_assignees(outcome.child_ids)).isdisjoint({
        "default",
        "iris",
        "mikilocal",
    })


def test_example4_recurring_loop_design_packet_proof_controller(kanban_home):
    tasks = [
        {
            "title": "Loop-design: design the recurring loop + stop conditions",
            "body": "d",
            "assignee": "claudebuilder",
            "parents": [],
        },
        {
            "title": "Loop-packet: build the first loop packet",
            "body": "b",
            "assignee": "claudebuilder",
            "parents": [0],
        },
        {
            "title": "Proof/review: prove the first packet works",
            "body": "pr",
            "assignee": "codexbuilder",
            "parents": [1],
        },
        {
            "title": "Controller: decide whether to continue the loop",
            "body": "c",
            "assignee": "default",
            "parents": [2],
        },
    ]
    _assert_gate_policy(tasks)
    with kb.connect() as conn:
        tid = kb.create_task(conn, title="make this a recurring loop", triage=True)

    outcome = _run_decompose(tid, tasks)
    assert outcome.ok, outcome.reason
    gates = [decomp.infer_gate(t["title"]) for t in tasks]
    assert gates == ["loop-design", "loop-packet", "proof", "controller"]
    # Controller card (final acceptance) is the one legitimately on default.
    assert _assignees(outcome.child_ids)[-1] == "default"
    assert "default" not in _assignees(outcome.child_ids)[:-1]


def test_example5_ambiguous_high_risk_uses_scout_verify_not_direct_build(kanban_home):
    tasks = [
        {
            "title": "Scout: investigate the ambiguous ask, approach A",
            "body": "a",
            "assignee": "claudebuilder",
            "parents": [],
        },
        {
            "title": "Scout: investigate the ambiguous ask, approach B",
            "body": "b",
            "assignee": "codexbuilder",
            "parents": [],
        },
        {
            "title": "Verify: synthesize scout findings and verify",
            "body": "v",
            "assignee": "glmbuilder",
            "parents": [0, 1],
        },
        {
            "title": "Controller: decide the next concrete step",
            "body": "c",
            "assignee": "default",
            "parents": [2],
        },
    ]
    _assert_gate_policy(tasks)
    with kb.connect() as conn:
        tid = kb.create_task(
            conn, title="something huge, unclear, high risk", triage=True
        )

    outcome = _run_decompose(tid, tasks)
    assert outcome.ok, outcome.reason
    gates = [decomp.infer_gate(t["title"]) for t in tasks]
    # First real work is scouting/verification, not a bare build gate.
    assert gates[0] == "scout" and "build" not in gates
    assert "verify" in gates and gates[-1] == "controller"
    # Two parallel scouts both start immediately.
    st = _statuses(outcome.child_ids)
    assert [st[c] for c in outcome.child_ids[:2]] == ["ready", "ready"]
    assert [st[c] for c in outcome.child_ids[2:]] == ["todo", "todo"]
