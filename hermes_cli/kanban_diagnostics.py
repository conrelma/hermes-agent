"""Kanban diagnostics — structured, actionable distress signals for tasks.

A ``Diagnostic`` is a machine-readable description of something that's wrong
with a kanban task: a hallucinated card id, a spawn crash-loop, a task
stuck blocked for too long, etc. Each one carries:

* A **kind** (canonical code; UI/tests match on this).
* A **severity** (``warning`` / ``error`` / ``critical``).
* A **title** (one-line human description) and **detail** (longer text).
* A list of **suggested actions** — structured entries the dashboard
  turns into buttons and the CLI turns into hints.

Rules run over (task, recent events, recent runs) and emit diagnostics.
They are stateless and read-only — no DB writes. Callers compute
diagnostics on demand (on ``/board`` load, ``/tasks/:id`` fetch, or
``hermes kanban diagnostics``).

Design goals:

* Fixable-on-the-operator's-side signals only (missing config, phantom
  ids, crash loop). Not "the provider returned 502 once" — that's a
  transient runtime blip, not a diagnostic.
* Recoverable: every diagnostic comes with at least one suggested
  recovery action the operator can actually take from the UI.
* Auto-clearing: when the underlying failure mode resolves (a clean
  ``completed`` event arrives, a spawn succeeds, the task gets
  unblocked), the diagnostic stops firing. The audit event trail stays.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Optional
import json
import time


# Severity rungs, ordered least → most urgent. The UI colors them
# amber (warning), orange (error), red (critical). Sorted outputs put
# critical first so operators see the worst fires at the top.
SEVERITY_ORDER = ("warning", "error", "critical")


def severity_at_or_above(severity: Optional[str], threshold: Optional[str]) -> bool:
    """Return True when ``severity`` meets or exceeds ``threshold``."""
    if threshold is None:
        return True
    if severity not in SEVERITY_ORDER or threshold not in SEVERITY_ORDER:
        return False
    return SEVERITY_ORDER.index(severity) >= SEVERITY_ORDER.index(threshold)


@dataclass
class DiagnosticAction:
    """A single recovery action attached to a diagnostic.

    The ``kind`` determines how both the UI and CLI render it:

    * ``reclaim`` / ``reassign`` — POST to the matching /tasks/:id/*
      endpoint; dashboard wires into the existing recovery popover.
    * ``unblock`` — PATCH status back to ``ready`` (for stuck-blocked
      diagnostics).
    * ``cli_hint`` — print/copy a shell command (e.g.
      ``hermes -p <profile> auth``). No HTTP side effect.
    * ``open_docs`` — deep-link to the docs URL named in ``payload.url``.
    * ``comment`` — nudge the operator to add a comment (for
      stuck-blocked tasks that need human input).

    ``suggested=True`` marks the action as the recommended first step;
    the UI highlights it. Multiple actions can be suggested if they're
    equally valid.
    """

    kind: str
    label: str
    payload: dict = field(default_factory=dict)
    suggested: bool = False

    def to_dict(self) -> dict:
        return {
            "kind": self.kind,
            "label": self.label,
            "payload": self.payload,
            "suggested": self.suggested,
        }


@dataclass
class Diagnostic:
    """One active distress signal on a task."""

    kind: str
    severity: str  # "warning" | "error" | "critical"
    title: str
    detail: str
    actions: list[DiagnosticAction] = field(default_factory=list)
    first_seen_at: int = 0
    last_seen_at: int = 0
    count: int = 1
    # Optional: the run id this diagnostic is scoped to. None = task-wide.
    run_id: Optional[int] = None
    # Optional structured payload for the UI (phantom ids, failure count).
    data: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "kind": self.kind,
            "severity": self.severity,
            "title": self.title,
            "detail": self.detail,
            "actions": [a.to_dict() for a in self.actions],
            "first_seen_at": self.first_seen_at,
            "last_seen_at": self.last_seen_at,
            "count": self.count,
            "run_id": self.run_id,
            "data": self.data,
        }


# ---------------------------------------------------------------------------
# Rule helpers
# ---------------------------------------------------------------------------


def _task_field(task, name, default=None):
    """Read a field from a task regardless of representation.

    Callers pass sqlite3.Row (dict-like with [] but no attribute
    access), kanban_db.Task dataclasses (attribute access), or plain
    dicts (both). This normalises them so rule functions don't have
    to branch on type each time.
    """
    if task is None:
        return default
    # sqlite Row + plain dicts both support mapping access; Row also
    # supports .keys().
    try:
        # Row raises IndexError if the key isn't a column in the query;
        # dicts return default via .get. Handle both.
        if hasattr(task, "keys") and name in task.keys():
            return task[name]
    except Exception:
        pass
    if isinstance(task, dict):
        return task.get(name, default)
    return getattr(task, name, default)


def _parse_payload(ev) -> dict:
    """Tolerate event.payload being either a dict or a JSON string."""
    p = _task_field(ev, "payload", None)
    if p is None:
        return {}
    if isinstance(p, dict):
        return p
    if isinstance(p, str):
        try:
            return json.loads(p) or {}
        except Exception:
            return {}
    return {}


def _event_kind(ev) -> str:
    return _task_field(ev, "kind", "") or ""


def _event_ts(ev) -> int:
    t = _task_field(ev, "created_at", 0)
    return int(t or 0)


def _active_hallucination_events(
    events: Iterable[Any],
    kind: str,
) -> list[Any]:
    """Return events of ``kind`` that have no ``completed``/``edited``
    event *strictly after* them. Walks chronologically: each clean
    event resets the accumulator; each matching event gets appended.

    Events must be sorted by id (i.e. arrival order); callers pass the
    task's full event list which the DB already returns in that order.
    """
    # Events arrive sorted by id asc (chronological). Walk once, track
    # which hallucination events are still "active" (no clean event
    # supersedes them).
    active: list[Any] = []
    for ev in events:
        k = _event_kind(ev)
        if k in {"completed", "edited"}:
            active.clear()
        elif k == kind:
            active.append(ev)
    return active


# Standard always-available actions. Every diagnostic can offer these as
# fallbacks regardless of kind — they're the two baseline recovery
# primitives the kernel supports.
def _generic_recovery_actions(task: Any, *, running: bool) -> list[DiagnosticAction]:
    out: list[DiagnosticAction] = []
    if running:
        out.append(
            DiagnosticAction(
                kind="reclaim",
                label="Reclaim task",
                payload={},
            )
        )
    out.append(
        DiagnosticAction(
            kind="reassign",
            label="Reassign to different profile",
            payload={"reclaim_first": running},
        )
    )
    return out


# ---------------------------------------------------------------------------
# Rule implementations
# ---------------------------------------------------------------------------

# Each rule takes (task, events, runs, now_ts, config) and returns
# zero or more Diagnostic instances. ``events`` / ``runs`` are lists of
# kanban_db.Event / kanban_db.Run (or plain dicts matching the same
# shape — for test convenience).

RuleFn = Callable[[Any, list[Any], list[Any], int, dict], list[Diagnostic]]


def _aux_slot_explicit(slot: Any) -> bool:
    """Return True if the auxiliary slot has user-supplied non-default fields.

    Defaults from ``DEFAULT_CONFIG`` use ``provider: "auto"`` with empty
    model/base_url/api_key — that path falls through to the main model. An
    "explicit" config is one where the user actively set a provider (not
    "auto"), or supplied a model / base_url / api_key.
    """
    if not isinstance(slot, dict):
        return False
    provider = str(slot.get("provider") or "").strip().lower()
    if provider and provider != "auto":
        return True
    for key in ("model", "base_url", "api_key"):
        if str(slot.get(key) or "").strip():
            return True
    return False


def _main_model_visible(raw_config: Any) -> bool:
    """Best-effort check that a main model is configured.

    Diagnostics runs in the dashboard process which may not share the CLI's
    runtime state, so we read the raw config dict. If we cannot prove the
    main model is set, we err on the side of NOT firing the diagnostic.
    """
    if not isinstance(raw_config, dict):
        return False
    model_cfg = raw_config.get("model")
    if isinstance(model_cfg, dict):
        provider = str(model_cfg.get("provider") or "").strip()
        model = str(
            model_cfg.get("default")
            or model_cfg.get("model")
            or model_cfg.get("name")
            or ""
        ).strip()
        return bool(provider and model)
    return bool(str(model_cfg or "").strip())


def triage_aux_status(config: Optional[dict]) -> Optional[dict]:
    """Inspect raw config and report whether triage paths look configured.

    Returns ``None`` when config context is unavailable (suppress diagnostic
    to avoid noisy false positives in tests / low-level callers). Otherwise
    returns a dict with:

      - ``auto_decompose``: bool — whether the dispatcher auto-runs decompose
      - ``decomposer_explicit``: bool — user-supplied decomposer slot
      - ``specifier_explicit``: bool — user-supplied specifier slot
      - ``main_model_visible``: bool — main model can serve as auto fallback
    """
    if not isinstance(config, dict):
        return None

    explicit = config.get("triage_aux_status")
    if isinstance(explicit, dict):
        return explicit

    aux = config.get("auxiliary")
    kanban_cfg = config.get("kanban") if isinstance(config.get("kanban"), dict) else {}

    # Have we been handed any config context at all? When neither auxiliary
    # nor kanban nor model keys are present, the caller is a low-level test
    # passing {} — stay silent.
    if not isinstance(aux, dict) and not kanban_cfg and "model" not in config:
        return None

    decomposer_explicit = False
    specifier_explicit = False
    if isinstance(aux, dict):
        decomposer_explicit = _aux_slot_explicit(aux.get("kanban_decomposer"))
        specifier_explicit = _aux_slot_explicit(aux.get("triage_specifier"))

    # ``auto_decompose`` defaults to True per kanban DEFAULT_CONFIG.
    auto_decompose = True
    if isinstance(kanban_cfg, dict) and "auto_decompose" in kanban_cfg:
        auto_decompose = bool(kanban_cfg.get("auto_decompose"))

    return {
        "auto_decompose": auto_decompose,
        "decomposer_explicit": decomposer_explicit,
        "specifier_explicit": specifier_explicit,
        "main_model_visible": _main_model_visible(config),
    }


def _positive_int(value: Any, default: int) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return default
    return parsed if parsed >= 1 else default


def _rule_hallucinated_cards(task, events, runs, now, cfg) -> list[Diagnostic]:
    """Blocked-hallucination gate fires: a worker called kanban_complete
    with created_cards that didn't exist or weren't created by the
    completing profile. Task stayed in its prior state; the operator
    needs to decide how to proceed.

    Auto-clears when a successful completion (or edit) follows the
    blocked event.
    """
    hits = _active_hallucination_events(events, "completion_blocked_hallucination")
    if not hits:
        return []
    phantom_ids: list[str] = []
    first = _event_ts(hits[0])
    last = _event_ts(hits[-1])
    for ev in hits:
        payload = _parse_payload(ev)
        for pid in payload.get("phantom_cards", []) or []:
            if pid not in phantom_ids:
                phantom_ids.append(pid)
    running = _task_field(task, "status") == "running"
    actions: list[DiagnosticAction] = []
    actions.append(
        DiagnosticAction(
            kind="comment",
            label="Add a comment explaining what to do",
            suggested=False,
        )
    )
    actions.extend(_generic_recovery_actions(task, running=running))
    return [
        Diagnostic(
            kind="hallucinated_cards",
            severity="error",
            title="Worker claimed cards that don't exist",
            detail=(
                f"The completing worker declared created_cards that either didn't "
                f"exist or weren't created by its profile. The completion was "
                f"blocked and the task stayed in its prior state. "
                f"Usually means the worker hallucinated ids instead of capturing "
                f"return values from kanban_create."
            ),
            actions=actions,
            first_seen_at=first,
            last_seen_at=last,
            count=len(hits),
            data={"phantom_ids": phantom_ids},
        )
    ]


def _rule_triage_aux_unavailable(task, events, runs, now, cfg) -> list[Diagnostic]:
    """A triage task cannot leave triage without an auxiliary helper.

    With the auto-decompose dispatcher (kanban.auto_decompose, default True),
    triage tasks fan out via ``auxiliary.kanban_decomposer`` and fall back to
    ``auxiliary.triage_specifier`` when the decomposer returns ``fanout=false``.
    With auto-decompose off, the user must run ``hermes kanban specify``,
    which only needs ``auxiliary.triage_specifier``.

    The default slot is ``provider: auto`` → auto-falls back to the main model,
    so this rule only fires when:

      - the relevant slot is explicitly set to something broken, OR
      - the auto fallback has no main model to fall back to.

    Config context is required; pass {} from tests to keep the rule silent.
    """
    if _task_field(task, "status") != "triage":
        return []

    status = triage_aux_status(cfg)
    if status is None:
        return []

    auto_decompose = bool(status.get("auto_decompose"))
    decomposer_explicit = bool(status.get("decomposer_explicit"))
    specifier_explicit = bool(status.get("specifier_explicit"))
    main_visible = bool(status.get("main_model_visible"))

    # Determine the primary slot and whether it is usable.
    if auto_decompose:
        primary_slot = "auxiliary.kanban_decomposer"
        primary_explicit = decomposer_explicit
        fallback_slot = "auxiliary.triage_specifier"
        fallback_explicit = specifier_explicit
        primary_desc = "decomposer"
        detail_path = (
            "Auto-decompose is on, so the dispatcher needs "
            "auxiliary.kanban_decomposer (with auxiliary.triage_specifier as "
            "a fallback for non-fan-out tasks)."
        )
    else:
        primary_slot = "auxiliary.triage_specifier"
        primary_explicit = specifier_explicit
        fallback_slot = "auxiliary.kanban_decomposer"
        fallback_explicit = decomposer_explicit
        primary_desc = "specifier"
        detail_path = (
            "Auto-decompose is off, so triage tasks need "
            "`hermes kanban specify`, which uses auxiliary.triage_specifier."
        )

    # The primary slot is usable when either: it was explicitly configured by
    # the user, OR the default `provider: auto` can fall back to the main
    # model. If both fail, we have a real configuration gap.
    if primary_explicit or main_visible:
        return []

    task_id = _task_field(task, "id") or "<task_id>"
    actions = [
        DiagnosticAction(
            kind="cli_hint",
            label=f"Configure {primary_slot}",
            payload={"command": (f"hermes config set {primary_slot}.provider auto")},
            suggested=True,
        ),
    ]
    if not fallback_explicit and not main_visible:
        actions.append(
            DiagnosticAction(
                kind="cli_hint",
                label=f"Or configure fallback {fallback_slot}",
                payload={
                    "command": (f"hermes config set {fallback_slot}.provider auto")
                },
            )
        )
    if not auto_decompose:
        actions.append(
            DiagnosticAction(
                kind="cli_hint",
                label=f"Specify manually: hermes kanban specify {task_id}",
                payload={"command": f"hermes kanban specify {task_id}"},
            )
        )

    return [
        Diagnostic(
            kind="triage_aux_unavailable",
            severity="warning",
            title=f"Triage {primary_desc} has no usable model",
            detail=(
                f"This task is still in triage and no working auxiliary model is "
                f"visible to the dispatcher. {detail_path} The default slot uses "
                f"`provider: auto` which falls back to the main model, but no main "
                f"model is configured either. Configure the slot directly or set a "
                f"main model so the auto fallback can take over."
            ),
            actions=actions,
            first_seen_at=now,
            last_seen_at=now,
            count=1,
            data={
                "task_id": task_id,
                "auto_decompose": auto_decompose,
                "primary_slot": primary_slot,
                "main_model_visible": main_visible,
            },
        )
    ]


def _rule_prose_phantom_refs(task, events, runs, now, cfg) -> list[Diagnostic]:
    """Advisory prose-scan: the completion summary mentions ``t_<hex>``
    ids that don't resolve. Non-blocking; surfaced as a warning only.

    Auto-clears when a fresh clean completion arrives AFTER the
    suspected event.
    """
    hits = _active_hallucination_events(events, "suspected_hallucinated_references")
    if not hits:
        return []
    phantom_refs: list[str] = []
    for ev in hits:
        for pid in _parse_payload(ev).get("phantom_refs", []) or []:
            if pid not in phantom_refs:
                phantom_refs.append(pid)
    running = _task_field(task, "status") == "running"
    return [
        Diagnostic(
            kind="prose_phantom_refs",
            severity="warning",
            title="Completion summary references unknown task ids",
            detail=(
                "The completion summary mentions task ids that don't resolve "
                "in this board's database. The completion itself succeeded, "
                "but downstream consumers parsing the summary may be pointed "
                "at cards that never existed."
            ),
            actions=_generic_recovery_actions(task, running=running),
            first_seen_at=_event_ts(hits[0]),
            last_seen_at=_event_ts(hits[-1]),
            count=len(hits),
            data={"phantom_refs": phantom_refs},
        )
    ]


def _rule_repeated_failures(task, events, runs, now, cfg) -> list[Diagnostic]:
    """Task's unified ``consecutive_failures`` counter is climbing —
    something about this task+profile combo is broken and each retry
    fails the same way. Triggers regardless of the specific failure
    mode (spawn error, timeout, crash) because operationally they
    all look the same: the kernel keeps retrying and the operator
    needs to intervene.

    Threshold: cfg["failure_threshold"]. Runtime callers should derive
    this from ``kanban.failure_limit`` unless the user explicitly set a
    diagnostics threshold, so the signal does not lag behind the
    dispatcher's circuit breaker.

    Accepts the legacy ``spawn_failure_threshold`` config key for
    back-compat.
    """
    threshold = _positive_int(
        cfg.get(
            "failure_threshold",
            cfg.get("spawn_failure_threshold", 3),
        ),
        3,
    )
    failure_limit = _positive_int(cfg.get("failure_limit"), threshold)
    # Read the new unified counter name, with a fallback to the legacy
    # column name so this rule keeps working against old DB rows the
    # caller somehow materialised without running the migration.
    failures = (
        _task_field(task, "consecutive_failures", None)
        if _task_field(task, "consecutive_failures", None) is not None
        else _task_field(task, "spawn_failures", 0)
    )
    if failures is None or failures < threshold:
        return []
    last_err = (
        _task_field(task, "last_failure_error", None)
        if _task_field(task, "last_failure_error", None) is not None
        else _task_field(task, "last_spawn_error", None)
    )
    assignee = _task_field(task, "assignee")

    # Classify the most recent failure by peeking at run outcomes so
    # the title + suggested action can be specific without a separate
    # per-outcome rule.
    ordered_runs = sorted(runs, key=lambda r: _task_field(r, "id", 0))
    most_recent_outcome = None
    for r in reversed(ordered_runs):
        oc = _task_field(r, "outcome")
        if oc in {"spawn_failed", "timed_out", "crashed"}:
            most_recent_outcome = oc
            break

    actions: list[DiagnosticAction] = []
    if most_recent_outcome == "spawn_failed" and assignee and assignee != "default":
        # Spawn is failing specifically — profile setup issue.
        actions.append(
            DiagnosticAction(
                kind="cli_hint",
                label=f"Verify profile: hermes -p {assignee} doctor",
                payload={"command": f"hermes -p {assignee} doctor"},
                suggested=True,
            )
        )
        actions.append(
            DiagnosticAction(
                kind="cli_hint",
                label=f"Fix profile auth: hermes -p {assignee} auth",
                payload={"command": f"hermes -p {assignee} auth"},
            )
        )
    elif most_recent_outcome in {"timed_out", "crashed"}:
        # Worker got off the ground but died. Logs are the right place
        # to diagnose; reclaim/reassign are the recovery levers.
        task_id = _task_field(task, "id")
        if task_id:
            actions.append(
                DiagnosticAction(
                    kind="cli_hint",
                    label=f"Check logs: hermes kanban log {task_id}",
                    payload={"command": f"hermes kanban log {task_id}"},
                    suggested=True,
                )
            )
    actions.extend(
        _generic_recovery_actions(
            task,
            running=_task_field(task, "status") == "running",
        )
    )

    severity = "critical" if failures >= threshold * 2 else "error"
    err_text = (last_err or "").strip() if last_err else ""
    err_snippet = (
        err_text[:500] + ("…" if len(err_text) > 500 else "") if err_text else ""
    )
    outcome_label = {
        "spawn_failed": "spawn",
        "timed_out": "timeout",
        "crashed": "crash",
    }.get(most_recent_outcome or "", "failure")
    if err_snippet:
        title = (
            f"Agent {outcome_label} x{failures}: {err_snippet.splitlines()[0][:160]}"
        )
        detail = (
            f"This task has failed {failures} times in a row "
            f"(most recent: {outcome_label}). Full last error:\n\n"
            f"{err_snippet}\n\n"
            f"The dispatcher circuit breaker is configured for "
            f"{failure_limit} consecutive non-success attempts. Fix the "
            f"root cause and reclaim or unblock the task to retry."
        )
    else:
        title = f"Agent {outcome_label} x{failures} (no error recorded)"
        detail = (
            f"This task has failed {failures} times in a row "
            f"(most recent: {outcome_label}) but no error text was "
            f"captured. Check the suggested command or the worker log."
        )
    return [
        Diagnostic(
            kind="repeated_failures",
            severity=severity,
            title=title,
            detail=detail,
            actions=actions,
            first_seen_at=now,
            last_seen_at=now,
            count=failures,
            data={
                "consecutive_failures": failures,
                "most_recent_outcome": most_recent_outcome,
                "last_error": last_err,
                "failure_threshold": threshold,
                "failure_limit": failure_limit,
            },
        )
    ]


def _rule_repeated_crashes(task, events, runs, now, cfg) -> list[Diagnostic]:
    """The worker spawns fine but keeps crashing mid-run. Check the last
    N runs' outcomes; N consecutive ``crashed`` without a successful
    ``completed`` means something about the task + profile combo is
    broken (OOM, missing dependency, tool it needs is down).

    Threshold: cfg["crash_threshold"] (default 2).

    Narrower than ``repeated_failures`` — fires earlier (2 crashes vs 3
    total failures) so the operator gets a crash-specific heads-up
    before the unified rule kicks in. Suppresses itself when the
    unified rule is also about to fire, to avoid double-flagging.
    """
    failure_threshold = int(
        cfg.get(
            "failure_threshold",
            cfg.get("spawn_failure_threshold", 3),
        )
    )
    unified_counter = _task_field(task, "consecutive_failures", 0) or 0
    # Unified rule will catch this — let it handle to avoid double fire.
    if unified_counter >= failure_threshold:
        return []

    threshold = int(cfg.get("crash_threshold", 2))
    ordered = sorted(runs, key=lambda r: _task_field(r, "id", 0))
    # Count trailing consecutive 'crashed' outcomes.
    consecutive = 0
    last_err = None
    for r in reversed(ordered):
        outcome = _task_field(r, "outcome")
        if outcome == "crashed":
            consecutive += 1
            if last_err is None:
                last_err = _task_field(r, "error")
        elif outcome in {"completed", "reclaimed"}:
            # A success (or manual reclaim) breaks the streak.
            break
        else:
            # Other outcomes (timed_out, blocked, spawn_failed, gave_up)
            # aren't crash signals — don't count them, but they also
            # don't break the crash streak.
            continue
    if consecutive < threshold:
        return []
    task_id = _task_field(task, "id")
    actions: list[DiagnosticAction] = []
    if task_id:
        actions.append(
            DiagnosticAction(
                kind="cli_hint",
                label=f"Check logs: hermes kanban log {task_id}",
                payload={"command": f"hermes kanban log {task_id}"},
                suggested=True,
            )
        )
    running = _task_field(task, "status") == "running"
    actions.extend(_generic_recovery_actions(task, running=running))
    severity = "critical" if consecutive >= threshold * 2 else "error"
    # Put the actual error up-front so operators see WHAT broke without
    # having to open the logs. Truncate defensively — these can be huge
    # (full tracebacks).
    err_text = (last_err or "").strip() if last_err else ""
    err_snippet = (
        err_text[:500] + ("…" if len(err_text) > 500 else "") if err_text else ""
    )
    if err_snippet:
        title = f"Agent crashed {consecutive}x: {err_snippet.splitlines()[0][:160]}"
        detail = (
            f"The last {consecutive} runs ended with outcome=crashed. "
            f"Full last error:\n\n{err_snippet}"
        )
    else:
        title = f"Agent crashed {consecutive}x (no error recorded)"
        detail = (
            f"The last {consecutive} runs ended with outcome=crashed but "
            f"no error text was captured. Check the worker log for more."
        )
    return [
        Diagnostic(
            kind="repeated_crashes",
            severity=severity,
            title=title,
            detail=detail,
            actions=actions,
            first_seen_at=now,
            last_seen_at=now,
            count=consecutive,
            data={"consecutive_crashes": consecutive, "last_error": last_err},
        )
    ]


def _rule_stuck_in_blocked(task, events, runs, now, cfg) -> list[Diagnostic]:
    """Task has been in ``blocked`` status for too long without a comment.

    Threshold: cfg["blocked_stale_hours"] (default 24).
    Surfaced as a warning so humans know there's a pending unblock.
    """
    hours = float(cfg.get("blocked_stale_hours", 24))
    status = _task_field(task, "status")
    if status != "blocked":
        return []
    # Find the most recent ``blocked`` event.
    last_blocked_ts = 0
    for ev in events:
        if _event_kind(ev) == "blocked":
            t = _event_ts(ev)
            last_blocked_ts = max(last_blocked_ts, t)
    if last_blocked_ts == 0:
        return []
    age_hours = (now - last_blocked_ts) / 3600.0
    if age_hours < hours:
        return []
    # Any comment / unblock after the block breaks the "stale" signal.
    for ev in events:
        if (
            _event_kind(ev) in {"commented", "unblocked"}
            and _event_ts(ev) > last_blocked_ts
        ):
            return []
    actions: list[DiagnosticAction] = [
        DiagnosticAction(
            kind="comment",
            label="Add a comment / unblock the task",
            suggested=True,
        ),
    ]
    return [
        Diagnostic(
            kind="stuck_in_blocked",
            severity="warning",
            title=f"Task has been blocked for {int(age_hours)}h",
            detail=(
                f"This task transitioned to blocked {int(age_hours)}h ago and "
                f"has had no comments or unblock attempts since. Blocked tasks "
                f"are waiting for human input — check the block reason and "
                f"either unblock with feedback or answer with a comment."
            ),
            actions=actions,
            first_seen_at=last_blocked_ts,
            last_seen_at=last_blocked_ts,
            count=1,
            data={"blocked_at": last_blocked_ts, "age_hours": round(age_hours, 1)},
        )
    ]


def _rule_block_unblock_cycling(task, events, runs, now, cfg) -> list[Diagnostic]:
    """Task has cycled through blocked → unblocked many times — the
    ``unblock`` is not fixing the underlying problem and the worker
    keeps re-blocking for substantially the same reason.

    ``_rule_stuck_in_blocked`` resets its timer on any ``commented`` /
    ``unblocked`` event, so a task that cycles every few minutes is
    invisible to it regardless of how many times it cycles (#29747
    gap 1). This rule complements that one by counting block→unblock
    cycles in a sliding window.

    Threshold: cfg["block_cycle_threshold"] (default 3) cycles within
    cfg["block_cycle_window_seconds"] (default 24h).
    """
    threshold = _positive_int(cfg.get("block_cycle_threshold"), 3)
    window_seconds = float(cfg.get("block_cycle_window_seconds", 24 * 3600))
    cycle_cutoff = now - window_seconds

    # Walk events chronologically (arrival order — callers pre-sort by
    # id, which is the canonical chronological order; ``created_at``
    # alone is insufficient because multiple events can share the same
    # second).  Count "blocked after unblocked" transitions: every time
    # a blocked event follows at least one unblocked event since the
    # last cycle was counted, that's a new cycle.
    cycles = 0
    seen_unblock_since_last_cycle = False
    initial_blocked_ts = 0
    last_cycle_blocked_ts = 0
    for ev in events:
        ts = _event_ts(ev)
        if ts < cycle_cutoff:
            continue
        kind = _event_kind(ev)
        if kind == "blocked":
            if initial_blocked_ts == 0:
                initial_blocked_ts = ts
            if seen_unblock_since_last_cycle:
                cycles += 1
                last_cycle_blocked_ts = ts
                seen_unblock_since_last_cycle = False
        elif kind == "unblocked":
            seen_unblock_since_last_cycle = True

    if cycles < threshold:
        return []

    task_id = _task_field(task, "id")
    actions: list[DiagnosticAction] = []
    if task_id:
        actions.append(
            DiagnosticAction(
                kind="cli_hint",
                label=f"Check block reasons: hermes kanban events {task_id}",
                payload={"command": f"hermes kanban events {task_id}"},
                suggested=True,
            )
        )
    return [
        Diagnostic(
            kind="block_unblock_cycling",
            severity="warning",
            title=f"Task block→unblock cycled {cycles}x in {int(window_seconds / 3600)}h",
            detail=(
                f"This task has been blocked {cycles} times after being "
                "unblocked, suggesting the unblock is not addressing the "
                "root cause and the worker keeps hitting the same wall. "
                "Review the block reasons in the event history; a different "
                "intervention (reassign, change scope, archive) may be needed."
            ),
            actions=actions,
            first_seen_at=int(initial_blocked_ts) if initial_blocked_ts else int(now),
            last_seen_at=int(last_cycle_blocked_ts)
            if last_cycle_blocked_ts
            else int(now),
            count=cycles,
            data={
                "cycles": cycles,
                "window_seconds": int(window_seconds),
            },
        )
    ]


def _rule_stranded_in_ready(task, events, runs, now, cfg) -> list[Diagnostic]:
    """Task has been in ``ready`` status for too long without any worker
    claiming it.

    Threshold: cfg["stranded_threshold_seconds"] (default 1800 = 30 min).

    Catches every "task waiting for a worker that never comes" case
    without caring WHY:

    * Operator typo'd the assignee — no profile or external worker matches.
    * Profile was deleted, leaving its tasks stranded.
    * External worker pool (Codex CLI, Claude Code lane, custom daemon)
      is down, hung, or wasn't started.
    * Dispatcher is misconfigured (wrong board, wrong HERMES_HOME).

    Pre-rule, all of these silently rotted in ``skipped_nonspawnable`` —
    the dispatcher correctly skipped them (good — no respawn loop) but
    nobody surfaced the fact that operator-actionable work was
    accumulating. The rule fires when a ready task's promoted-to-ready
    timestamp is older than the threshold AND the assignee is non-empty
    (truly unassigned tasks have their own ``skipped_unassigned`` signal
    on the dispatcher and a different operator response).

    The signal is age-based on purpose: it's identity-agnostic, so it
    works for Hermes profiles, registered lanes, external workers, and
    typos uniformly. No registry to curate, no per-board allowlist.
    """
    threshold_seconds = float(cfg.get("stranded_threshold_seconds", 30 * 60))
    status = _task_field(task, "status")
    if status != "ready":
        return []
    # Skip tasks with a live claim — they're being worked on, even if
    # the worker hasn't reported progress yet (run-level liveness
    # extends the claim TTL; we don't want to second-guess that here).
    if _task_field(task, "claim_lock"):
        return []
    assignee = _task_field(task, "assignee") or ""
    if not assignee.strip():
        # Unassigned tasks: the dispatcher's ``skipped_unassigned`` is
        # already the right signal. A separate diagnostic here would
        # double-flag the same condition.
        return []

    # Find the most recent event that put this task into ready.
    # ``created`` covers tasks born ready; ``promoted`` covers parent-
    # done auto-promotion; ``reclaimed`` covers TTL/crash recovery;
    # ``unblocked`` covers human-driven resumes.
    READY_TRANSITION_KINDS = {
        "created",
        "promoted",
        "reclaimed",
        "unblocked",
    }
    last_ready_ts = 0
    for ev in events:
        if _event_kind(ev) in READY_TRANSITION_KINDS:
            t = _event_ts(ev)
            last_ready_ts = max(last_ready_ts, t)

    # Fallback: if no qualifying event exists (very old task or events
    # truncated), fall back to ``created_at`` on the task row. Better
    # to occasionally over-flag an ancient task than miss a stranded one.
    if last_ready_ts == 0:
        last_ready_ts = int(_task_field(task, "created_at", default=0) or 0)
    if last_ready_ts == 0:
        return []

    age_seconds = now - last_ready_ts
    if age_seconds < threshold_seconds:
        return []

    # Format the age in the largest sensible unit.
    if age_seconds >= 3600:
        age_str = f"{age_seconds / 3600:.1f}h"
    else:
        age_str = f"{int(age_seconds / 60)}m"

    # Severity escalates with age. Below 2x threshold = warning;
    # 2x – 6x = error; beyond 6x = critical (something is clearly
    # broken, not just slow).
    if age_seconds >= threshold_seconds * 6:
        severity = "critical"
    elif age_seconds >= threshold_seconds * 2:
        severity = "error"
    else:
        severity = "warning"

    actions = [
        DiagnosticAction(
            kind="reassign",
            label="Reassign to a different worker",
            payload={"current_assignee": assignee},
        ),
        DiagnosticAction(
            kind="cli_hint",
            label="Check dispatcher status",
            payload={"command": "hermes kanban diagnostics"},
        ),
    ]

    return [
        Diagnostic(
            kind="stranded_in_ready",
            severity=severity,
            title=f"Ready for {age_str} with no worker",
            detail=(
                f"This task has been ready for {age_str} but nothing has "
                f"claimed it. Common causes: assignee {assignee!r} is "
                f"misspelled, the profile was deleted, or the external "
                f"worker pool for this lane is down. Confirm the assignee "
                f"is correct and that a worker is actually polling for it."
            ),
            actions=actions,
            first_seen_at=last_ready_ts,
            last_seen_at=last_ready_ts,
            count=1,
            data={
                "ready_since": last_ready_ts,
                "age_seconds": int(age_seconds),
                "assignee": assignee,
                "threshold_seconds": int(threshold_seconds),
            },
        )
    ]


# Registry — order matters: rules higher on the list render first when
# severity ties. Add new rules here.
_RULES: list[RuleFn] = [
    _rule_hallucinated_cards,
    _rule_triage_aux_unavailable,
    _rule_prose_phantom_refs,
    _rule_repeated_failures,
    _rule_repeated_crashes,
    _rule_stuck_in_blocked,
    _rule_block_unblock_cycling,
    _rule_stranded_in_ready,
]


# Known kinds (for the UI's filter / legend / i18n keys). Update when
# rules are added.
DIAGNOSTIC_KINDS = (
    "hallucinated_cards",
    "triage_aux_unavailable",
    "prose_phantom_refs",
    "repeated_failures",
    "repeated_crashes",
    "stuck_in_blocked",
    "block_unblock_cycling",
    "stranded_in_ready",
)


DEFAULT_CONFIG = {
    # Match the dispatcher default (kanban.failure_limit) so repeated-failure
    # diagnostics do not lag behind the default auto-block threshold.
    "failure_threshold": 2,
    # Legacy alias accepted at read time by _rule_repeated_failures.
    "spawn_failure_threshold": 2,
    "crash_threshold": 2,
    "blocked_stale_hours": 24,
    # Stranded-task threshold. 30 min by default — below that, the
    # signal is dominated by tasks that are about to be claimed on the
    # next dispatcher tick (default 60s) and would just be noise.
    "stranded_threshold_seconds": 30 * 60,
}


def config_from_kanban_config(kanban_cfg: Optional[dict]) -> dict:
    """Build diagnostics config from the runtime ``kanban`` config section.

    ``kanban.diagnostics.failure_threshold`` remains an explicit override.
    Otherwise, derive the repeated-failure threshold from
    ``kanban.failure_limit`` so CLI/dashboard diagnostics match the
    dispatcher's actual circuit-breaker threshold.
    """
    kanban_cfg = kanban_cfg or {}
    diag_cfg = dict(kanban_cfg.get("diagnostics") or {})
    diag_cfg.setdefault(
        "failure_limit",
        kanban_cfg.get("failure_limit", DEFAULT_CONFIG["failure_threshold"]),
    )
    if (
        "failure_threshold" not in diag_cfg
        and "spawn_failure_threshold" not in diag_cfg
    ):
        diag_cfg["failure_threshold"] = diag_cfg["failure_limit"]
    return diag_cfg


def config_from_runtime_config(raw_config: Optional[dict]) -> dict:
    """Build diagnostics config from the full Hermes runtime config.

    Carries through ``kanban``, ``auxiliary``, and ``model`` keys so triage-
    aware rules can inspect the active aux-helper and main-model state.
    Folds the ``kanban`` block through ``config_from_kanban_config`` so the
    repeated-failure threshold derivation still applies.
    """
    raw_config = raw_config or {}
    if not isinstance(raw_config, dict):
        return {}
    cfg: dict = {}
    kanban_cfg = raw_config.get("kanban")
    if isinstance(kanban_cfg, dict):
        cfg.update(config_from_kanban_config(kanban_cfg))
        cfg["kanban"] = kanban_cfg
    for key in ("auxiliary", "model"):
        value = raw_config.get(key)
        if value is not None:
            cfg[key] = value
    return cfg


# ---------------------------------------------------------------------------
# Board-level guardrails (Packet 7)
#
# The per-task rules above answer "what's wrong with THIS card". The rules
# below answer "what's wrong with the ORCHESTRATION CONFIG itself" — profile
# roster drift, a fanout-to-nowhere default assignee, a supervisor profile
# whose description doesn't say it's an external runtime, an auto-decomposer
# with no model, loop cards with no stop condition, review-required cards with
# no gate. These are fleet-scoped: they inspect the config + the set of active
# assignees, not one task in isolation, so they emit ONCE for the board rather
# than firing per-card (which would be noise). They stay silent in a known-good
# lab state (single ``default`` profile, empty ``default_assignee``, a main
# model configured, no loop-shaped cards).
#
# All board rules are read-only and defensive: any missing context (no profile
# list, no config) suppresses the dependent rule rather than guessing.
# ---------------------------------------------------------------------------

# Statuses a card is "done with" — board rules skip these so historical cards
# don't get re-flagged forever.
_TERMINAL_STATUSES = {"done", "archived"}

# Description substrings that satisfy the "external runtime contract" for a
# supervisor/builder profile (#4). A supervisor profile dispatches work to an
# external CLI runtime (e.g. ``run-cli.py --agent claude``); its description
# should say so, otherwise the decomposer/operator can't tell it apart from a
# native Hermes model.
_RUNTIME_CONTRACT_TERMS = (
    "external",
    "runtime",
    "run-cli",
    "run_cli",
    "--agent",
    "cli",
    "launch",
    "supervis",
    "tmux",
    "headless",
)

# Name substrings that mark a profile as a builder/supervisor lane (#4).
# ponytail: name heuristic, not a config field — the repo has no first-class
# "is_supervisor" flag. Add a ``kanban.supervisor_profiles`` list if the
# convention ever stops holding.
_SUPERVISOR_NAME_HINTS = ("builder", "supervisor", "orchestrator")


def _profile_map(profiles: Optional[Iterable[Any]]) -> Optional[dict[str, str]]:
    """Normalise a profile roster to ``{name: description}``.

    Accepts a list of dicts (``{"name", "description"}``) or objects with
    ``.name`` / ``.description`` (e.g. ``profiles.ProfileInfo``). Returns
    ``None`` when no roster is supplied so profile-dependent rules stay
    silent instead of guessing every assignee is dead.
    """
    if profiles is None:
        return None
    out: dict[str, str] = {}
    for p in profiles:
        if isinstance(p, dict):
            name = str(p.get("name") or "").strip()
            desc = str(p.get("description") or "").strip()
        else:
            name = str(getattr(p, "name", "") or "").strip()
            desc = str(getattr(p, "description", "") or "").strip()
        if name:
            out[name] = desc
    return out


def _active_assignees(tasks: Iterable[Any]) -> dict[str, int]:
    """Map assignee -> count of active (non-terminal) cards using it."""
    counts: dict[str, int] = {}
    for t in tasks:
        if _task_field(t, "status") in _TERMINAL_STATUSES:
            continue
        a = (_task_field(t, "assignee") or "").strip()
        if a:
            counts[a] = counts.get(a, 0) + 1
    return counts


def _looks_like_supervisor(name: str) -> bool:
    low = name.lower()
    return any(hint in low for hint in _SUPERVISOR_NAME_HINTS)


def _board_kanban_cfg(config: Optional[dict]) -> Optional[dict]:
    if not isinstance(config, dict):
        return None
    kb_cfg = config.get("kanban")
    return kb_cfg if isinstance(kb_cfg, dict) else None


def _rule_missing_profile_descriptions(tasks, profiles_map, config, now):
    """#1 — active assignees whose profile has no description.

    An undescribed profile forces the decomposer to route on name alone.
    Only fires for assignees actually in use on the board and skips the
    base ``default`` profile (legitimately description-free).
    """
    if profiles_map is None:
        return []
    active = _active_assignees(tasks)
    offenders = sorted(
        a
        for a in active
        if a != "default" and a in profiles_map and not profiles_map[a]
    )
    if not offenders:
        return []
    return [
        Diagnostic(
            kind="missing_profile_description",
            severity="warning",
            title=f"{len(offenders)} active profile(s) have no description",
            detail=(
                "These profiles are assigned to active cards but have no "
                "description, so the kanban decomposer can only route to them by "
                "name. Describe each so role-based routing works: "
                + ", ".join(offenders)
                + "."
            ),
            actions=[
                DiagnosticAction(
                    kind="cli_hint",
                    label=f"Describe profile: hermes -p {offenders[0]} profile describe",
                    payload={"command": f"hermes -p {offenders[0]} profile describe"},
                    suggested=True,
                )
            ],
            first_seen_at=now,
            last_seen_at=now,
            count=len(offenders),
            data={"profiles": offenders},
        )
    ]


def _rule_unknown_assignees(tasks, profiles_map, config, now):
    """#2 — active cards assigned to a profile that doesn't exist.

    Identity-based (fires immediately), complementing ``stranded_in_ready``
    (age-based). A dead assignee = typo or deleted profile; the card will
    never be claimed.
    """
    if profiles_map is None:
        return []
    known = set(profiles_map) | {"default"}
    active = _active_assignees(tasks)
    offenders: dict[str, int] = {a: n for a, n in active.items() if a not in known}
    if not offenders:
        return []
    names = sorted(offenders)
    total = sum(offenders.values())
    return [
        Diagnostic(
            kind="unknown_assignee",
            severity="error",
            title=f"{total} active card(s) assigned to unknown profile(s)",
            detail=(
                "These assignees match no installed profile — likely a typo or a "
                "deleted profile. Cards assigned to them will never be claimed: "
                + ", ".join(f"{a} (x{offenders[a]})" for a in names)
                + ". "
                "Check spelling or reassign."
            ),
            actions=[
                DiagnosticAction(
                    kind="cli_hint",
                    label="List installed profiles: hermes profile list",
                    payload={"command": "hermes profile list"},
                    suggested=True,
                ),
            ],
            first_seen_at=now,
            last_seen_at=now,
            count=total,
            data={"assignees": names},
        )
    ]


def _rule_default_assignee_is_orchestrator(tasks, profiles_map, config, now):
    """#3 — ``kanban.default_assignee`` dumps unmatched children on the
    orchestrator / default profile without explicit opt-in.

    Only fires when the value is *explicitly set* (non-empty) to the
    orchestrator profile or the literal ``default`` — the shipped empty
    default stays quiet. Suppressed by ``kanban.default_assignee_approved:
    true`` (read-only opt-in acknowledging the routing).
    """
    kb_cfg = _board_kanban_cfg(config)
    if kb_cfg is None:
        return []
    default_assignee = str(kb_cfg.get("default_assignee") or "").strip()
    if not default_assignee:
        return []
    if kb_cfg.get("default_assignee_approved"):
        return []
    orchestrator = str(kb_cfg.get("orchestrator_profile") or "").strip()
    is_orchestrator = bool(orchestrator) and default_assignee == orchestrator
    if not (default_assignee == "default" or is_orchestrator):
        return []
    target = "the orchestrator profile" if is_orchestrator else "the default profile"
    return [
        Diagnostic(
            kind="default_assignee_is_orchestrator",
            severity="warning",
            title=f"default_assignee routes unmatched work to {target}",
            detail=(
                f"kanban.default_assignee is set to {default_assignee!r}, so every "
                f"child the decomposer can't match to a specialist lands on "
                f"{target} instead of a builder. If that's intentional, set "
                f"kanban.default_assignee_approved: true to silence this. "
                f"Otherwise point it at a builder profile."
            ),
            actions=[
                DiagnosticAction(
                    kind="cli_hint",
                    label="Acknowledge: hermes config set kanban.default_assignee_approved true",
                    payload={
                        "command": "hermes config set kanban.default_assignee_approved true"
                    },
                )
            ],
            first_seen_at=now,
            last_seen_at=now,
            count=1,
            data={"default_assignee": default_assignee, "orchestrator": orchestrator},
        )
    ]


def _rule_supervisor_missing_runtime_contract(tasks, profiles_map, config, now):
    """#4 — a builder/supervisor profile in active use whose description
    doesn't document its external-runtime contract.

    Gated on active use so it never fires for an idle/unused profile in a
    lab roster. An empty description or one with none of the contract terms
    (external/runtime/run-cli/cli/launch/...) fires.
    """
    if profiles_map is None:
        return []
    active = _active_assignees(tasks)
    offenders = []
    for name in sorted(active):
        if not _looks_like_supervisor(name):
            continue
        desc = profiles_map.get(name)
        if desc is None:
            continue  # unknown profile — that's #2's job, not this one.
        low = desc.lower()
        if not any(term in low for term in _RUNTIME_CONTRACT_TERMS):
            offenders.append(name)
    if not offenders:
        return []
    return [
        Diagnostic(
            kind="supervisor_missing_runtime_contract",
            severity="warning",
            title=f"{len(offenders)} supervisor profile(s) lack a runtime contract",
            detail=(
                "These builder/supervisor profiles are assigned active cards but "
                "their descriptions don't say they dispatch to an external runtime "
                "(e.g. run-cli.py --agent). Operators and the decomposer can't tell "
                "them apart from a native model. Describe the external runtime "
                "contract for: " + ", ".join(offenders) + "."
            ),
            actions=[
                DiagnosticAction(
                    kind="cli_hint",
                    label=f"Describe: hermes -p {offenders[0]} profile describe",
                    payload={"command": f"hermes -p {offenders[0]} profile describe"},
                    suggested=True,
                )
            ],
            first_seen_at=now,
            last_seen_at=now,
            count=len(offenders),
            data={"profiles": offenders},
        )
    ]


def _rule_decomposer_unavailable(tasks, profiles_map, config, now):
    """#5 — auto-decompose is on but no decomposer/specifier model is
    reachable. Board-level, proactive: fires without needing a triage task
    to already be stuck (that's the per-task ``triage_aux_unavailable``).
    """
    status = triage_aux_status(config)
    if status is None:
        return []
    if not status.get("auto_decompose"):
        return []
    usable = (
        status.get("decomposer_explicit")
        or status.get("specifier_explicit")
        or status.get("main_model_visible")
    )
    if usable:
        return []
    return [
        Diagnostic(
            kind="decomposer_unavailable",
            severity="warning",
            title="Auto-decompose is on but no decomposer model is configured",
            detail=(
                "kanban.auto_decompose is on, so triage cards fan out via "
                "auxiliary.kanban_decomposer, but neither that slot, "
                "auxiliary.triage_specifier, nor a main model is configured. Triage "
                "cards will pile up undecomposed. Configure a decomposer or a main "
                "model."
            ),
            actions=[
                DiagnosticAction(
                    kind="cli_hint",
                    label="Configure decomposer: hermes config set auxiliary.kanban_decomposer.provider auto",
                    payload={
                        "command": "hermes config set auxiliary.kanban_decomposer.provider auto"
                    },
                    suggested=True,
                )
            ],
            first_seen_at=now,
            last_seen_at=now,
            count=1,
            data={"auto_decompose": True},
        )
    ]


def _loop_guardrail_gaps(title: str, body: str, max_runtime_seconds: Any) -> list[str]:
    """Return which loop guardrails a loop-shaped card is missing.

    Checks the card text (title+body) for verifier / stop-condition / max-time
    evidence. ``max_runtime_seconds`` set on the row also satisfies max-time.
    """
    low = f"{title or ''}\n{body or ''}".lower()
    gaps: list[str] = []
    if "verifier" not in low:
        gaps.append("verifier")
    if not any(
        s in low
        for s in (
            "stop condition",
            "stop-condition",
            "stop_condition",
            "run until",
            "until done",
            "acceptance criteria",
        )
    ):
        gaps.append("stop-condition")
    has_max_col = False
    try:
        has_max_col = int(max_runtime_seconds or 0) > 0
    except (TypeError, ValueError):
        has_max_col = False
    if not has_max_col and not any(
        s in low
        for s in (
            "max_runtime",
            "max runtime",
            "wall-clock",
            "wall clock",
            "time cap",
            "runtime cap",
        )
    ):
        gaps.append("max-time")
    return gaps


def _rule_loop_cards_missing_guardrails(
    tasks,
    profiles_map,
    config,
    now,
    links_by_task=None,
):
    """#6 — loop-like cards / loop packets with no verifier, stop condition,
    or max-runtime cap. Uses the decomposer's own ``looks_like_loop`` scan so
    the diagnostic and the decomposition policy agree on what "loop-shaped"
    means. Aggregates into one board diagnostic listing the offending cards.

    A loop *root* / loop-design card that has already fanned out into children
    is suppressed: once decomposed, the loop guardrails live in the
    loop-engineering child graph (loop-design→packet→proof→controller, forced
    by the decomposer), not in the root card's own text — so flagging the root
    is a false positive. ``links_by_task`` is optional; when absent (low-level
    callers) the rule keeps its pre-suppression behavior.
    """
    try:
        from hermes_cli.kanban_decompose import looks_like_loop
    except Exception:
        return []  # decomposer unavailable — skip rather than crash.
    links_by_task = links_by_task or {}
    offenders: list[dict] = []
    for t in tasks:
        if _task_field(t, "status") in _TERMINAL_STATUSES:
            continue
        title = _task_field(t, "title") or ""
        body = _task_field(t, "body") or ""
        if not looks_like_loop(f"{title}\n{body}"):
            continue
        tid = _task_field(t, "id")
        # ponytail: "has any children" == already decomposed. Enough to clear
        # the root-card false positive; tighten to require verifier/controller
        # child kinds only if a shallow-decompose case slips through.
        if (links_by_task.get(tid) or {}).get("children"):
            continue
        gaps = _loop_guardrail_gaps(
            title,
            body,
            _task_field(t, "max_runtime_seconds"),
        )
        if gaps:
            offenders.append({"id": tid, "missing": gaps})
    if not offenders:
        return []
    ids = [o["id"] for o in offenders if o["id"]]
    lines = "; ".join(
        f"{o['id']}: missing {', '.join(o['missing'])}" for o in offenders
    )
    return [
        Diagnostic(
            kind="loop_card_missing_guardrails",
            severity="warning",
            title=f"{len(offenders)} loop card(s) missing verifier/stop/max-time",
            detail=(
                "These cards read as loop-like / autonomous / recurring but don't "
                "specify the required loop guardrails (a verifier lane, a stop "
                "condition, and a max-runtime cap). Unbounded loops burn budget and "
                "never terminate cleanly. Add the missing pieces: " + lines + "."
            ),
            actions=[
                DiagnosticAction(
                    kind="cli_hint",
                    label="Re-decompose with loop guardrails: hermes kanban decompose <id>",
                    payload={"command": "hermes kanban decompose <id>"},
                    suggested=True,
                )
            ],
            first_seen_at=now,
            last_seen_at=now,
            count=len(offenders),
            data={"cards": offenders, "task_ids": ids},
        )
    ]


def _rule_review_required_no_gate(
    tasks,
    profiles_map,
    config,
    now,
    events_by_task,
    links_by_task,
):
    """#7 — a card blocked for review has no linked review gate card.

    Needs event + link context (supplied by the CLI); stays silent without
    it. Detects the review-required handoff from the latest ``blocked`` event
    reason and flags it when the card has no linked parent/child gate. Packet
    4B's watchdog may already route these; this is the passive diagnostic
    mirror for boards where the watchdog isn't running.
    """
    if events_by_task is None or links_by_task is None:
        return []
    offenders: list[str] = []
    for t in tasks:
        if _task_field(t, "status") != "blocked":
            continue
        tid = _task_field(t, "id")
        if not tid:
            continue
        evs = events_by_task.get(tid) or []
        # Latest blocked event's reason.
        reason = ""
        for ev in evs:
            if _event_kind(ev) == "blocked":
                p = _parse_payload(ev)
                reason = str(p.get("reason") or "")
        if "review" not in reason.lower():
            continue
        links = links_by_task.get(tid) or {}
        children = links.get("children") or []
        parents = links.get("parents") or []
        if not children and not parents:
            offenders.append(tid)
    if not offenders:
        return []
    return [
        Diagnostic(
            kind="review_required_no_gate",
            severity="warning",
            title=f"{len(offenders)} review-required card(s) with no linked gate",
            detail=(
                "These cards are blocked awaiting review but aren't linked to any "
                "review/gate card, so the review has nowhere to land and the card "
                "will sit blocked. Link a review gate or route it through the "
                "review lane: " + ", ".join(offenders) + "."
            ),
            actions=[
                DiagnosticAction(
                    kind="cli_hint",
                    label="Inspect: hermes kanban events <id>",
                    payload={"command": "hermes kanban events <id>"},
                    suggested=True,
                )
            ],
            first_seen_at=now,
            last_seen_at=now,
            count=len(offenders),
            data={"task_ids": offenders},
        )
    ]


# Board rules that need only (tasks, profiles_map, config, now).
_BOARD_RULES: list[Callable] = [
    _rule_missing_profile_descriptions,
    _rule_unknown_assignees,
    _rule_default_assignee_is_orchestrator,
    _rule_supervisor_missing_runtime_contract,
    _rule_decomposer_unavailable,
]

BOARD_DIAGNOSTIC_KINDS = (
    "missing_profile_description",
    "unknown_assignee",
    "default_assignee_is_orchestrator",
    "supervisor_missing_runtime_contract",
    "decomposer_unavailable",
    "loop_card_missing_guardrails",
    "review_required_no_gate",
)


def compute_board_diagnostics(
    tasks: Iterable[Any],
    *,
    profiles: Optional[Iterable[Any]] = None,
    config: Optional[dict] = None,
    now: Optional[int] = None,
    events_by_task: Optional[dict] = None,
    links_by_task: Optional[dict] = None,
) -> list[Diagnostic]:
    """Run board-level orchestration guardrails and return active diagnostics.

    Fleet-scoped: inspects the config + the roster of active assignees, not a
    single card. Read-only. Missing context (no ``profiles`` / no ``config`` /
    no event+link maps) suppresses the dependent rules instead of guessing, so
    low-level callers and a clean lab state stay quiet.

    ``profiles`` is a roster of ``{name, description}`` dicts or ProfileInfo-like
    objects; ``events_by_task`` / ``links_by_task`` are only needed for the
    review-gate rule (#7).
    """
    now_ts = int(now if now is not None else time.time())
    tasks = list(tasks)
    profiles_map = _profile_map(profiles)
    out: list[Diagnostic] = []
    for rule in _BOARD_RULES:
        try:
            out.extend(rule(tasks, profiles_map, config, now_ts))
        except Exception:
            # A broken board rule must never crash the dashboard/CLI.
            continue
    try:
        out.extend(
            _rule_loop_cards_missing_guardrails(
                tasks, profiles_map, config, now_ts, links_by_task
            )
        )
    except Exception:
        pass
    try:
        out.extend(
            _rule_review_required_no_gate(
                tasks,
                profiles_map,
                config,
                now_ts,
                events_by_task,
                links_by_task,
            )
        )
    except Exception:
        pass
    severity_idx = {s: i for i, s in enumerate(SEVERITY_ORDER)}
    out.sort(key=lambda d: -severity_idx.get(d.severity, -1))
    return out


def compute_task_diagnostics(
    task,
    events: list,
    runs: list,
    *,
    now: Optional[int] = None,
    config: Optional[dict] = None,
) -> list[Diagnostic]:
    """Run every rule against a single task's state and return a
    severity-sorted list of active diagnostics.

    Sorting: critical first, then error, then warning; ties broken by
    most-recent ``last_seen_at``.
    """
    now_ts = int(now if now is not None else time.time())
    config = config or {}
    cfg = {**DEFAULT_CONFIG, **config}
    if (
        "failure_threshold" not in config
        and "spawn_failure_threshold" not in config
        and "failure_limit" in config
    ):
        cfg["failure_threshold"] = _positive_int(
            config.get("failure_limit"),
            DEFAULT_CONFIG["failure_threshold"],
        )
    out: list[Diagnostic] = []
    for rule in _RULES:
        try:
            out.extend(rule(task, events, runs, now_ts, cfg))
        except Exception:
            # A broken rule must never crash the dashboard. Rule bugs
            # get caught in tests; in production we'd rather drop the
            # diagnostic than 500 a whole /board request.
            continue
    severity_idx = {s: i for i, s in enumerate(SEVERITY_ORDER)}
    out.sort(
        key=lambda d: (
            -severity_idx.get(d.severity, -1),
            -(d.last_seen_at or 0),
        )
    )
    return out
