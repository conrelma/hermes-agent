"""Kanban decomposer — fan a triage task out into a graph of child tasks.

Invoked by ``hermes kanban decompose [task_id | --all]`` and the
auto-decompose path in the gateway dispatcher loop. Reads the user's
profile roster (with descriptions) and asks the auxiliary LLM to
return a task graph in JSON. Then atomically creates the children,
links them under the root, and flips the root ``triage -> todo``.

The root task stays alive and becomes the parent of every leaf child,
so when the whole graph completes the root wakes back up — its
assignee (the orchestrator profile) gets a chance to judge completion
and add more tasks if the work isn't done yet.

Design notes
------------

* Mirrors the shape of ``hermes_cli/kanban_specify.py``: lazy aux
  client import inside the function, lenient response parse, never
  raises on expected failure modes.

* The system prompt sees the *configured* profile roster — names plus
  descriptions plus the default fallback. Profiles without a
  description are still listed (with a note) so the decomposer can
  match on name as a fallback, but the user has an obvious incentive
  to describe them.

* ``fanout=false`` collapses to the same effect as ``kanban specify``:
  we tighten the body and flip ``triage -> todo`` as a single task,
  no children created. This makes ``decompose`` a strict superset of
  ``specify`` from the user's perspective.

* If the LLM picks an assignee that doesn't exist as a profile, we
  rewrite it to the configured ``default_assignee`` (or the default
  profile if unset). A child task NEVER ends up with ``assignee=None``.
"""

from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass
from typing import Optional

from hermes_cli import kanban_db as kb
from hermes_cli import profiles as profiles_mod

logger = logging.getLogger(__name__)


_SYSTEM_PROMPT = """You are the Kanban decomposer for the Hermes Agent board.

A user dropped a rough idea into the Triage column. Decompose it in TWO
ordered decisions — do not skip step 1:

  STEP 1 — CHOOSE THE GATE GRAPH FIRST.
  Before you think about who runs anything, decide the shape of the work:
  which quality gates it must pass and in what order. A "gate" is a stage of
  work (plan, design, build, QA, review/land, semantic validation, live
  verification, loop-design, scout, verify, controller decision). Pick the
  graph that fits the task class:

    - tiny obvious task              -> a single specified card (fanout=false)
    - normal code bug/feature        -> build -> review/land
    - UI / dashboard change          -> plan/design -> build -> QA -> review/land
    - data / reporting work          -> build -> semantic validation -> review/land
    - infra / live DB / scheduler /
      watchdog                       -> risk/plan -> build -> live verification -> review/land
    - risky / ambiguous / unknown    -> parallel scout(s)/builder(s) -> verifier/synthesizer -> controller decision
    - loop / autonomous / recurring  -> loop-design -> first loop-packet -> proof/review -> controller decision

  Express each gate as a card whose TITLE is prefixed with the gate keyword,
  e.g. "Plan: ...", "Build: ...", "QA: ...", "Review/land: ...",
  "Verify: ...", "Loop-design: ...", "Controller: ...". The gate a card
  represents comes from its TITLE and its DEPENDENCIES (parents) — not from a
  special profile. Later gates depend on earlier ones via "parents".

  STEP 2 — ASSIGN A RUNTIME LANE TO EACH GATE.
  Only now pick who runs each card, matching the gate to a profile's
  DESCRIPTION in the roster below. The gate identity already lives in the
  title/dependencies; the assignee just names the runtime lane that executes
  it.

You will be given:
  - The original task title and body
  - The list of available profiles (each with name + description)
  - The fallback "default_assignee" used when no profile fits

Output a single JSON object with this exact shape:

  {
    "fanout": true,
    "rationale": "<one sentence naming the gate graph you chose>",
    "tasks": [
      {
        "title": "<Gate: concrete task title, imperative, <= 80 chars>",
        "body":  "<detailed spec for the worker on this child task>",
        "assignee": "<profile name from the roster, or null for default>",
        "parents": [<int>, ...]
      },
      ...
    ]
  }

Rules:
  - "parents" is a list of INDICES (0-based) into this same "tasks" list,
    expressing gate ordering / data dependencies. Cards with no parents run
    in PARALLEL. A card with parents waits until every parent completes.
    This is how the gate graph is encoded: a review/land card lists the
    build card as its parent; a QA card lists the build card; and so on.
  - Prefer parallelism only WITHIN a gate (e.g. two independent build
    cards), never by dropping a required downstream gate. Do not collapse
    build and review/land into one card.
  - Use 2-6 cards for normal work. Don't create 20 tiny cards. Don't cram a
    multi-gate task into 1 card.

  Assignee (runtime lane) policy:
  - Use ONLY assignee names that appear in the roster below. Do NOT invent
    role profiles like "planner", "reviewer", "qa", "verifier" — those are
    GATES (encoded in the title), not profiles. Route every gate to a real
    runtime lane from the roster, matching on its DESCRIPTION.
  - When no roster profile fits a card, use null; the system routes it to
    the default_assignee.
  - The default / controller profile is for decomposition, controller
    decisions, and final acceptance — do NOT assign implementation, build,
    or review gates to it.
  - Do NOT route code build or code review gates to personal-assistant or
    local-desktop lanes (e.g. an "iris" PA profile or a "mikilocal" local
    profile); those are not code-builder lanes. Send build/review to a
    coding-builder lane per its description.
  - Each child card body is what a fresh worker reads with no other context —
    be specific about goal, approach, and acceptance criteria.

  Optional per-card HARD FIELDS (advanced — omit entirely for normal work):
  A task object may ALSO carry any of these safe fields to make its gate
  enforceable instead of prose-only. Use them only when clearly useful:
    - "skills": ["name", ...]         force-load these skill bundles for the card
    - "max_runtime_seconds": <int>    hard runtime cap before the worker is killed
    - "max_retries": <int>            per-card failure-retry budget
    - "goal_mode": true               run the card as a bounded goal loop
    - "goal_max_turns": <int>         turn budget when goal_mode is true
    - "moa_synthesis_required": true  require a mixture-of-agents synthesis gate
    - "idempotency_key": "<str>"      dedupe key for the created card
  Any other field is ignored. Do NOT invent fields not listed here.

  LOOP-ENGINEERING RULES (autonomous / recurring / never-ending work):
  Some asks are loops, not one-shot deliverables. Treat the task as loop-like
  when the title or body implies repeated or open-ended execution. Triggers
  (case-insensitive) include at least: "recurring", "watcher", "autonomous",
  "Ralph-lite", "keep improving", "manage until done",
  "take as many turns as needed" (also: "watch for", "monitor", "on a
  schedule", "every day/hour/week", "keep going until", "continuously").

  NEVER route loop-like work as a bare build card or as one open-ended "loop"
  card. It MUST fan out to exactly this bounded graph, in order (each stage a
  separate card, later stages depending on earlier via "parents"):

      Loop-design  ->  first Loop-packet (bounded)  ->  Proof/review  ->  Controller decision

  - Loop-design (gate 0, no parents): design the loop BEFORE any of it runs.
    Its body MUST specify a Loop Card containing ALL of these fields, each
    named explicitly: purpose, trigger, cycle unit, owner, verifier,
    acceptance criteria, validation checks, state/evidence, guardrails, and
    first packet. Route to a coding-builder lane (NOT the controller). Consider
    "skills": ["kanban-orchestrator"] when the loop orchestrates other cards.
  - Loop-packet (gate 1, parent = loop-design): build ONE bounded iteration —
    never an unbounded loop. Its body MUST specify: max iterations/time,
    validation, forbidden actions, stop condition, evidence location. Make the
    bound enforceable with HARD FIELDS, not just prose:
        "skills": ["loop-packets"]            force the bounded-packet discipline
        "max_runtime_seconds": <cap>          a real wall-clock cap
        "max_retries": 1                      low — a failing packet must stop, not thrash
        "goal_mode": true, "goal_max_turns": <small int>   bound the iteration count
        "idempotency_key": "<stable-key>"     so a re-run does not duplicate the packet
  - Proof/review (gate 2, parent = loop-packet): prove the first packet
    actually worked before any further iteration. Set
    "moa_synthesis_required": true to force a real proof/synthesis gate, and
    name a builder lane as verifier (NOT the controller).
  - Controller decision (gate 3, parent = proof/review): the ONLY card on the
    default / controller lane. It decides whether to spawn the next packet,
    stop, or hand back. A loop must never self-perpetuate without this
    decision.

  A loop graph missing the loop-design gate, a stop condition, or the
  controller decision is malformed — expand it, never collapse it.

When the task is genuinely a single unit of work (no useful decomposition),
return:

  {
    "fanout": false,
    "rationale": "<one sentence>",
    "title": "<tightened title>",
    "body":  "<concrete spec for a single worker>",
    "assignee": "<profile name from the roster, or null for default>"
  }

In that case the task stays as one work item, just with a tightened spec and
a concrete assignee. If no profile fits, use null and the system will route to
the default_assignee.

No preamble, no closing remarks, no code fences. Output only the JSON object.
"""


_USER_TEMPLATE = """Task id: {task_id}
Title: {title}
Body:
{body}

Available profiles (assignees you may pick from):
{roster}

Default assignee (used when no profile fits a task): {default_assignee}
"""


_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.MULTILINE)


# Ordered by priority: the first needle found in the title's gate prefix wins.
# Order matters where one keyword contains another or where a compound prefix
# (e.g. "Loop-design", "Proof/review", "Live verification") must resolve to the
# earlier-stage / more-specific gate rather than a substring of it.
_GATE_KEYWORDS: tuple[tuple[str, str], ...] = (
    ("loop-design", "loop-design"),
    ("loop-packet", "loop-packet"),
    ("loop", "loop"),
    ("risk", "risk/plan"),
    ("plan/design", "plan/design"),
    ("plan", "plan"),
    ("scout", "scout"),
    ("proof", "proof"),  # before "review": "Proof/review"
    ("semantic", "semantic-validation"),
    ("validation", "validation"),
    ("validate", "validation"),
    ("qa", "qa"),
    ("live verification", "live-verification"),  # before "verify"/"design"
    ("live verify", "live-verification"),
    ("design", "design"),
    ("build", "build"),
    ("implement", "build"),
    ("review/land", "review/land"),
    ("review", "review"),
    ("land", "review/land"),
    ("verification", "verify"),
    ("verify", "verify"),
    ("synth", "synthesize"),
    ("controller", "controller"),
)


def infer_gate(title: str) -> Optional[str]:
    """Infer the gate a card represents from its title prefix keyword.

    Soft convention only (Packet 4): the decomposer prompt asks the LLM to
    prefix each card title with its gate ("Build: ...", "Review/land: ...").
    This reads that convention back for observability/logging and for tests
    that assert the emitted graph shape. Returns ``None`` when no keyword
    matches. No DB fields are involved — hard gate fields are Packet 5.
    """
    if not isinstance(title, str) or not title.strip():
        return None
    low = title.lower()
    # Prefer a match at the very start of the title (the "Gate: ..." prefix),
    # then fall back to anywhere in the title.
    head = low.split(":", 1)[0] if ":" in low else low
    for needle, label in _GATE_KEYWORDS:
        if needle in head:
            return label
    for needle, label in _GATE_KEYWORDS:
        if needle in low:
            return label
    return None


# Loop-engineering triggers (Packet 6): phrases in a root task's title/body
# that mark the work as loop-like / autonomous / recurring and therefore
# require the loop-design -> loop-packet -> proof/review -> controller graph.
# The named seven are the required set; the rest are natural aliases.
_LOOP_TRIGGERS: tuple[str, ...] = (
    "recurring",
    "watcher",
    "watch for",
    "autonomous",
    "ralph-lite",
    "ralph lite",
    "keep improving",
    "manage until done",
    "take as many turns as needed",
    "as many turns as needed",
    "keep going until",
    "run until",
    "on a schedule",
    "every day",
    "every hour",
    "every week",
    "continuously",
    "monitor",
)


def looks_like_loop(text: str) -> bool:
    """True when the text reads as loop-like / autonomous / recurring work.

    Deterministic substring scan mirroring ``infer_gate``. Used only for
    observability — warn when a loop-shaped root did NOT fan out to a
    loop-design gate — and to give the loop-engineering policy a runnable,
    prompt-independent check. It never overrides the LLM's decomposition.

    ponytail: naive substring heuristic (e.g. "monitor" matches broadly). If
    false positives ever matter, gate on word boundaries / the root title only.
    """
    if not isinstance(text, str) or not text.strip():
        return False
    low = text.lower()
    return any(trig in low for trig in _LOOP_TRIGGERS)


@dataclass
class DecomposeOutcome:
    """Result of decomposing a single triage task."""

    task_id: str
    ok: bool
    reason: str = ""
    fanout: bool = False
    child_ids: list[str] | None = None
    new_title: Optional[str] = None


def _truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[: limit - 1] + "…"


def _extract_json_blob(raw: str) -> Optional[dict]:
    if not raw:
        return None
    stripped = _FENCE_RE.sub("", raw.strip())
    first = stripped.find("{")
    last = stripped.rfind("}")
    if first == -1 or last == -1 or last <= first:
        return None
    candidate = stripped[first : last + 1]
    try:
        val = json.loads(candidate)
    except (ValueError, json.JSONDecodeError):
        return None
    if not isinstance(val, dict):
        return None
    return val


def _profile_author() -> str:
    """Mirror of ``hermes_cli.kanban._profile_author``."""
    return os.environ.get("HERMES_PROFILE") or os.environ.get("USER") or "decomposer"


def _load_config() -> dict:
    try:
        from hermes_cli.config import load_config

        return load_config() or {}
    except Exception:
        return {}


def _resolve_orchestrator_profile(cfg: dict) -> str:
    """Resolve which profile owns the root/orchestration task after fan-out.

    Falls back to the active default profile when ``kanban.orchestrator_profile``
    is unset, so a task is never stranded for lack of an orchestrator.
    """
    kanban_cfg = cfg.get("kanban", {}) if isinstance(cfg, dict) else {}
    explicit = (kanban_cfg.get("orchestrator_profile") or "").strip()
    if explicit:
        try:
            if profiles_mod.profile_exists(explicit):
                return explicit
        except Exception:
            pass
    # Fall back to the active default profile.
    try:
        return profiles_mod.get_active_profile_name() or "default"
    except Exception:
        return "default"


def _resolve_default_assignee(cfg: dict) -> str:
    """Resolve which profile catches child tasks the orchestrator can't route."""
    kanban_cfg = cfg.get("kanban", {}) if isinstance(cfg, dict) else {}
    explicit = (kanban_cfg.get("default_assignee") or "").strip()
    if explicit:
        try:
            if profiles_mod.profile_exists(explicit):
                return explicit
        except Exception:
            pass
    try:
        return profiles_mod.get_active_profile_name() or "default"
    except Exception:
        return "default"


def _build_roster() -> tuple[list[dict], set[str]]:
    """Return (roster_for_prompt, valid_assignee_names).

    Each roster entry is ``{name, description, has_description}``. The
    valid-set is used after the LLM responds to rewrite invalid
    assignees to the default fallback.
    """
    roster: list[dict] = []
    valid: set[str] = set()
    try:
        all_profiles = profiles_mod.list_profiles()
    except Exception as exc:
        logger.warning("decompose: failed to list profiles: %s", exc)
        return roster, valid
    for p in all_profiles:
        desc = (p.description or "").strip()
        roster.append({
            "name": p.name,
            "description": desc or f"(no description; profile named {p.name!r})",
            "has_description": bool(desc),
        })
        valid.add(p.name)
    return roster, valid


def _format_roster(roster: list[dict]) -> str:
    if not roster:
        return "  (no profiles installed — decomposer cannot route work)"
    lines = []
    for entry in roster:
        tag = "" if entry["has_description"] else " ⚠ undescribed"
        lines.append(f"  - {entry['name']}{tag}: {entry['description']}")
    return "\n".join(lines)


def _normalize_assignee_choice(
    assignee: object,
    *,
    default_assignee: str,
    valid_names: set[str],
) -> str:
    """Return a valid assignee, falling back to ``default_assignee``.

    Fan-out children and the single-task fallback should share the same
    routing guarantee: promoted work must not be left unassigned.
    """
    if not isinstance(assignee, str) or not assignee.strip():
        return default_assignee
    chosen = assignee.strip()
    if chosen not in valid_names:
        return default_assignee
    return chosen


def decompose_task(
    task_id: str,
    *,
    author: Optional[str] = None,
    timeout: Optional[int] = None,
) -> DecomposeOutcome:
    """Decompose a triage task into a graph of child tasks.

    Returns an outcome describing what happened. Never raises for
    expected failure modes (task not in triage, no aux client
    configured, API error, malformed response, decomposer returned
    fanout=true with empty task list) — those surface via ``ok=False``.
    """
    with kb.connect_closing() as conn:
        task = kb.get_task(conn, task_id)
    if task is None:
        return DecomposeOutcome(task_id, False, "unknown task id")
    if task.status != "triage":
        return DecomposeOutcome(
            task_id, False, f"task is not in triage (status={task.status!r})"
        )

    cfg = _load_config()
    orchestrator = _resolve_orchestrator_profile(cfg)
    default_assignee = _resolve_default_assignee(cfg)
    kanban_cfg = cfg.get("kanban", {}) if isinstance(cfg, dict) else {}
    auto_promote = bool(kanban_cfg.get("auto_promote_children", True))
    roster, valid_names = _build_roster()

    try:
        from agent.auxiliary_client import (  # type: ignore
            get_auxiliary_extra_body,
            get_text_auxiliary_client,
        )
    except Exception as exc:
        logger.debug("decompose: auxiliary client import failed: %s", exc)
        return DecomposeOutcome(task_id, False, "auxiliary client unavailable")

    try:
        client, model = get_text_auxiliary_client("kanban_decomposer")
    except Exception as exc:
        logger.debug("decompose: get_text_auxiliary_client failed: %s", exc)
        return DecomposeOutcome(task_id, False, "auxiliary client unavailable")

    if client is None or not model:
        return DecomposeOutcome(task_id, False, "no auxiliary client configured")

    user_msg = _USER_TEMPLATE.format(
        task_id=task.id,
        title=_truncate(task.title or "", 400),
        body=_truncate(task.body or "(no body)", 4000),
        roster=_format_roster(roster),
        default_assignee=default_assignee,
    )

    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
            temperature=0.3,
            max_tokens=4000,
            timeout=timeout or 180,
            extra_body=get_auxiliary_extra_body() or None,
        )
    except Exception as exc:
        logger.info(
            "decompose: API call failed for %s (%s)",
            task_id,
            exc,
        )
        return DecomposeOutcome(task_id, False, f"LLM error: {type(exc).__name__}")

    try:
        raw = resp.choices[0].message.content or ""
    except Exception:
        raw = ""

    parsed = _extract_json_blob(raw)
    if parsed is None:
        return DecomposeOutcome(task_id, False, "LLM returned malformed JSON")

    fanout = bool(parsed.get("fanout"))
    audit_author = author or _profile_author()

    if not fanout:
        # Fall back to single-task spec promotion (same effect as specify).
        new_title = parsed.get("title")
        new_body = parsed.get("body")
        title_val = (
            new_title.strip()
            if isinstance(new_title, str) and new_title.strip()
            else None
        )
        body_val = new_body if isinstance(new_body, str) and new_body.strip() else None
        assignee_val = None
        if not task.assignee:
            assignee_val = _normalize_assignee_choice(
                parsed.get("assignee"),
                default_assignee=default_assignee,
                valid_names=valid_names,
            )
        if title_val is None and body_val is None:
            return DecomposeOutcome(
                task_id,
                False,
                "decomposer returned fanout=false with no title/body",
            )
        with kb.connect_closing() as conn:
            ok = kb.specify_triage_task(
                conn,
                task_id,
                title=title_val,
                body=body_val,
                assignee=assignee_val,
                author=audit_author,
            )
        if not ok:
            return DecomposeOutcome(
                task_id,
                False,
                "task moved out of triage before promotion",
            )
        return DecomposeOutcome(
            task_id,
            True,
            "single task (no fanout)",
            fanout=False,
            new_title=title_val,
        )

    raw_tasks = parsed.get("tasks") or []
    if not isinstance(raw_tasks, list) or not raw_tasks:
        return DecomposeOutcome(
            task_id,
            False,
            "decomposer returned fanout=true with empty tasks list",
        )

    # Rewrite invalid assignees to the default fallback. Never leave a
    # task with assignee=None — the user explicitly does not want that.
    children: list[dict] = []
    for idx, entry in enumerate(raw_tasks):
        if not isinstance(entry, dict):
            return DecomposeOutcome(
                task_id,
                False,
                f"tasks[{idx}] is not an object",
            )
        title = entry.get("title")
        if not isinstance(title, str) or not title.strip():
            return DecomposeOutcome(
                task_id,
                False,
                f"tasks[{idx}].title is missing or empty",
            )
        body = entry.get("body")
        if not isinstance(body, str):
            body = ""
        assignee = entry.get("assignee")
        chosen = _normalize_assignee_choice(
            assignee,
            default_assignee=default_assignee,
            valid_names=valid_names,
        )
        if (
            isinstance(assignee, str)
            and assignee.strip()
            and assignee.strip() not in valid_names
        ):
            logger.info(
                "decompose: task %s child %d picked unknown assignee %r — "
                "routing to default_assignee %r",
                task_id,
                idx,
                assignee,
                default_assignee,
            )
        parents = entry.get("parents") or []
        if not isinstance(parents, list):
            parents = []
        # Clean parent indices: drop non-int and out-of-range.
        clean_parents = [
            p
            for p in parents
            if isinstance(p, int) and 0 <= p < len(raw_tasks) and p != idx
        ]
        child = {
            "title": title.strip()[:200],
            "body": body.strip(),
            "assignee": chosen,
            "parents": clean_parents,
        }
        # Carry through only the safe hard gate fields the decomposer LLM may
        # emit (runtime cap, retry cap, forced skill, bounded goal loop, MoA
        # synthesis gate, idempotency). This is the strip point for arbitrary
        # LLM-supplied fields: any key NOT in the allow-list is dropped here and
        # never reaches a DB write. kb.decompose_triage_task then validates the
        # values and fail-closes on anything malformed.
        for key in kb.CHILD_HARD_FIELD_KEYS:
            if key in entry:
                child[key] = entry[key]
        children.append(child)

    # Log the chosen gate graph (soft, title-derived) for observability so
    # operators can see the plan/build/review/QA/verify/loop shape the
    # decomposer emitted before the children are created.
    logger.info(
        "decompose: task %s gate graph -> %s",
        task_id,
        " ; ".join(
            f"[{i}] {infer_gate(c['title']) or '?'} -> {c['assignee']}"
            f"{' (after ' + ','.join(map(str, c['parents'])) + ')' if c['parents'] else ''}"
            for i, c in enumerate(children)
        ),
    )

    # Loop-engineering guardrail (Packet 6, observability only): if the root
    # reads as loop-like but the emitted graph has no loop-design/loop-packet
    # gate, the decomposer ignored the loop policy. Warn — never block/rewrite,
    # so we stay a policy layer, not a second decomposer.
    if looks_like_loop(f"{task.title or ''}\n{task.body or ''}") and not any(
        (infer_gate(c["title"]) or "").startswith("loop") for c in children
    ):
        logger.warning(
            "decompose: task %s reads as loop-like but its graph has no loop "
            "gate — loop-engineering policy wants loop-design -> loop-packet -> "
            "proof/review -> controller",
            task_id,
        )

    try:
        with kb.connect_closing() as conn:
            child_ids = kb.decompose_triage_task(
                conn,
                task_id,
                root_assignee=orchestrator,
                children=children,
                author=audit_author,
                auto_promote=auto_promote,
            )
    except ValueError as exc:
        return DecomposeOutcome(task_id, False, f"DB rejected graph: {exc}")
    except Exception as exc:
        logger.exception("decompose: DB error on task %s", task_id)
        return DecomposeOutcome(task_id, False, f"DB error: {type(exc).__name__}")

    if child_ids is None:
        return DecomposeOutcome(
            task_id,
            False,
            "task moved out of triage before decomposition",
        )

    return DecomposeOutcome(
        task_id,
        True,
        f"decomposed into {len(child_ids)} children",
        fanout=True,
        child_ids=child_ids,
    )


def list_triage_ids(*, tenant: Optional[str] = None) -> list[str]:
    """Return task ids currently in the triage column."""
    with kb.connect_closing() as conn:
        rows = kb.list_tasks(
            conn,
            status="triage",
            tenant=tenant,
            limit=1000,
        )
    return [row.id for row in rows]
