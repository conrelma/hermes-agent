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


# --------------------------------------------------------------------------- #
# 3. Packet 6 — loop-engineering policy                                        #
# --------------------------------------------------------------------------- #


def test_prompt_names_the_loop_triggers():
    """The seven required loop triggers are named so the LLM recognises them."""
    p = decomp._SYSTEM_PROMPT.lower()
    for trig in (
        "recurring",
        "watcher",
        "autonomous",
        "ralph-lite",
        "keep improving",
        "manage until done",
        "take as many turns as needed",
    ):
        assert trig in p, f"loop trigger {trig!r} missing from prompt"


def test_prompt_requires_loop_card_fields():
    """Loop-design card must demand every Loop Card field."""
    p = decomp._SYSTEM_PROMPT.lower()
    for field in (
        "purpose",
        "trigger",
        "cycle unit",
        "owner",
        "verifier",
        "acceptance criteria",
        "validation checks",
        "state/evidence",
        "guardrails",
        "first packet",
    ):
        assert field in p, f"loop-card field {field!r} missing from prompt"


def test_prompt_requires_loop_packet_bounds():
    """Loop-packet card must demand its bounding fields incl. a stop condition."""
    p = decomp._SYSTEM_PROMPT.lower()
    for field in (
        "max iterations",
        "validation",
        "forbidden actions",
        "stop condition",
        "evidence location",
    ):
        assert field in p, f"loop-packet field {field!r} missing from prompt"


def test_prompt_forces_loop_hard_fields():
    """The loop graph is made enforceable via Packet 5 hard fields."""
    p = decomp._SYSTEM_PROMPT.lower()
    assert "loop-packets" in p  # forced bounded-packet skill
    assert "kanban-orchestrator" in p  # forced orchestrator skill
    assert "moa_synthesis_required" in p  # proof/synthesis gate
    assert "max_retries" in p and "idempotency_key" in p
    # The bounded loop graph is spelled out end-to-end.
    assert "loop-design" in p and "loop-packet" in p
    assert "proof/review" in p and "controller" in p


@pytest.mark.parametrize(
    "text,expected",
    [
        ("make Kanban hygiene a recurring loop", True),
        ("set up a watcher for failed jobs", True),
        ("run this autonomously", True),
        ("do a Ralph-lite pass on the backlog", True),
        ("keep improving the dashboard", True),
        ("manage until done, no hand-holding", True),
        ("take as many turns as needed to finish", True),
        ("monitor the queue continuously", True),
        # Non-loop, one-shot asks must NOT trip the trigger scan.
        ("fix the auth token off-by-one bug", False),
        ("build a CSV export for the report", False),
        ("diagnose why the dashboard is slow", False),
        ("", False),
    ],
)
def test_looks_like_loop(text, expected):
    assert decomp.looks_like_loop(text) is expected


def test_example6_recurring_loop_forces_bounded_graph_and_hard_fields(kanban_home):
    """`make Kanban hygiene a recurring loop` -> loop-design -> first loop-packet
    -> proof/review -> controller, with Packet 5 hard fields landing on the
    packet and the MoA proof gate on the review card."""
    tasks = [
        {
            "title": "Loop-design: design the Kanban-hygiene recurring loop",
            "body": (
                "Loop Card — purpose: keep the board clean; trigger: daily; "
                "cycle unit: one board sweep; owner: claudebuilder; verifier: "
                "codexbuilder; acceptance criteria: no stale cards; validation "
                "checks: counts reconcile; state/evidence: board_hygiene.log; "
                "guardrails: never delete provenance; first packet: sweep once."
            ),
            "assignee": "claudebuilder",
            "parents": [],
            "skills": ["kanban-orchestrator"],
        },
        {
            "title": "Loop-packet: run the first bounded hygiene sweep",
            "body": (
                "max iterations/time: 1 sweep / 900s; validation: counts "
                "reconcile; forbidden actions: no deletes; stop condition: "
                "zero stale cards or cap hit; evidence location: "
                "board_hygiene.log"
            ),
            "assignee": "claudebuilder",
            "parents": [0],
            "skills": ["loop-packets"],
            "max_runtime_seconds": 900,
            "max_retries": 1,
            "goal_mode": True,
            "goal_max_turns": 3,
            "idempotency_key": "kanban-hygiene-packet-1",
        },
        {
            "title": "Proof/review: prove the first hygiene packet worked",
            "body": "verify the sweep against the evidence log",
            "assignee": "codexbuilder",
            "parents": [1],
            "moa_synthesis_required": True,
        },
        {
            "title": "Controller: decide whether to run the next packet",
            "body": "decide continue / stop / hand back",
            "assignee": "default",
            "parents": [2],
        },
    ]
    _assert_gate_policy(tasks)
    with kb.connect() as conn:
        tid = kb.create_task(
            conn, title="make Kanban hygiene a recurring loop", triage=True
        )

    outcome = _run_decompose(tid, tasks)
    assert outcome.ok, outcome.reason
    assert len(outcome.child_ids) == 4

    # The bounded loop graph shape.
    gates = [decomp.infer_gate(t["title"]) for t in tasks]
    assert gates == ["loop-design", "loop-packet", "proof", "controller"]

    # Only the design card runs now; every later gate waits its parent.
    st = _statuses(outcome.child_ids)
    assert st[outcome.child_ids[0]] == "ready"
    assert [st[c] for c in outcome.child_ids[1:]] == ["todo", "todo", "todo"]

    # Controller (final acceptance) is the only card on the default lane.
    assert _assignees(outcome.child_ids)[-1] == "default"
    assert "default" not in _assignees(outcome.child_ids)[:-1]

    with kb.connect() as conn:
        design = kb.get_task(conn, outcome.child_ids[0])
        packet = kb.get_task(conn, outcome.child_ids[1])
        proof = kb.get_task(conn, outcome.child_ids[2])

    # Loop-design body carries the verifier + first-packet Loop Card fields.
    assert "verifier" in design.body.lower()
    assert "first packet" in design.body.lower()
    assert design.skills == ["kanban-orchestrator"]

    # Packet 5 hard fields survived onto the bounded loop-packet.
    assert packet.skills == ["loop-packets"]
    assert packet.max_runtime_seconds == 900
    assert packet.max_retries == 1
    assert packet.goal_mode is True
    assert packet.goal_max_turns == 3
    assert packet.idempotency_key == "kanban-hygiene-packet-1"
    assert "stop condition" in packet.body.lower()

    # Proof/review card carries the MoA synthesis proof gate.
    assert kb.task_requires_moa_synthesis(proof)


def test_non_loop_examples_are_not_loop_shaped(kanban_home):
    """Normal code/data/UI roots don't read as loops and keep their graphs."""
    # These canonical roots must not trip the loop trigger scan.
    assert not decomp.looks_like_loop("fix auth token expiry off-by-one")
    assert not decomp.looks_like_loop("dashboard is slow and incorrect")
    assert not decomp.looks_like_loop("export the monthly report as CSV")

    # And a normal build->review graph is still policy-clean (no loop gate).
    tasks = [
        {
            "title": "Build: fix the off-by-one",
            "body": "b",
            "assignee": "claudebuilder",
            "parents": [],
        },
        {
            "title": "Review/land: review and merge",
            "body": "r",
            "assignee": "codexbuilder",
            "parents": [0],
        },
    ]
    _assert_gate_policy(tasks)
    gates = [decomp.infer_gate(t["title"]) for t in tasks]
    assert "loop-design" not in gates and "loop-packet" not in gates
