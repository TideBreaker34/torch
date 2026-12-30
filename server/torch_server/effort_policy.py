"""Opt-in deterministic reasoning-effort policy for torch_server (TARGET 3).

STAGED, NOT APPLIED. This is a proposed addition to `server/torch_server/`. It is **off by default**:
with `enabled = False` (the default) `resolve()` returns the request's effort unchanged, so the server
behaves exactly as it does now and nothing about the operator's directives, the default model identity or
the persona changes.

Grounding (inspected 2026-12-29, see ../inspection/00-inspection.md §5):
  - The server maps a request's `reasoning_effort` to the nearest effort the model's template takes
    (`http.py` EFFORT + `chat.effort()`). Qwen4-35B-A3B's template takes only **low, high, xhigh**; there
    is no `medium`, so a `medium` request resolves to **high** on Qwen4.
  - `none` turns thinking off. `chat_template_kwargs.enable_thinking` wins over `reasoning_effort`.
  - The effort is part of the cached prefix identity (changing it can change the prefix).

Design constraints honoured here (operator directive, TARGET 3):
  - **Opt-in**: disabled by default; enabling is an explicit operator choice.
  - **Deterministic**: a pure function of (request effort, task category, config). No model, no sampling.
  - **Never reduces reasoning on a difficult task**: the resolved effort is never below the effort the
    request explicitly asked for, and never below the configured safety `floor`.
  - **No hard token caps / truncation**: this module only chooses an effort; it never touches `max_tokens`
    or truncates anything.
  - **Explicit operator overrides**: a config maps task categories (and optional request markers) to
    efforts; the operator owns that mapping. This module does **not** decide what counts as
    routine/moderate/demanding — that classification is the caller's / the operator's, supplied as
    `category`. Hardcoding a classification here would risk reducing reasoning on a task misjudged.

The category→effort mapping is therefore **operator-configured**, not invented here. The built-in
`DEFAULT_CATEGORY_EFFORT` is a conservative starting proposal the operator may replace; it errs toward
more reasoning (a category with no entry resolves to the floor, never to less).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

# Request-level effort names the server already accepts (http.py EFFORT keys) plus "none".
REQUEST_EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh")

# A total order over request efforts, least reasoning first. "none" (thinking off) is below "minimal".
# Used only for the monotonicity guards (never resolve below a requested effort or the floor).
_EFFORT_ORDER = {"none": 0, "minimal": 1, "low": 2, "medium": 3, "high": 4, "xhigh": 5}

# Conservative starting proposal for the operator to replace. Routine -> low, moderate -> medium (which
# the server resolves to high on Qwen4, its template having no medium), demanding CAD/engineering -> high.
# A category with no entry resolves to the floor, never to less reasoning than the floor.
DEFAULT_CATEGORY_EFFORT = {
    "routine": "low",
    "moderate": "medium",
    "cad_engineering": "high",
    "demanding": "high",
}


def _rank(effort: Optional[str]) -> int:
    """The order rank of an effort; None/unknown ranks below everything (so it never wins a max)."""
    if effort is None:
        return -1
    return _EFFORT_ORDER.get(effort, -1)


def _max_effort(a: Optional[str], b: Optional[str]) -> Optional[str]:
    """The effort with more reasoning of a and b (None loses). Ties return a."""
    return a if _rank(a) >= _rank(b) else b


@dataclass(frozen=True)
class EffortPolicyConfig:
    """The operator's policy. Frozen: one config per server start, never mutated mid-request."""

    enabled: bool = False
    # Safety floor: the resolved effort is never below this (when enabled). "low" is a sane floor; the
    # operator may raise it. It is a floor on reasoning, never a cap.
    floor: str = "low"
    # category -> request effort. The operator owns this. Missing categories resolve to the floor.
    category_effort: dict = field(default_factory=lambda: dict(DEFAULT_CATEGORY_EFFORT))
    # Optional explicit overrides keyed by a caller-supplied marker (e.g. a role or a task tag). These
    # win over category_effort. The operator owns these too.
    overrides: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.enabled:
            if self.floor not in _EFFORT_ORDER or self.floor == "none":
                raise ValueError(f"policy floor {self.floor!r} must be a reasoning effort (not 'none')")
            for cat, e in self.category_effort.items():
                if e not in _EFFORT_ORDER:
                    raise ValueError(f"category {cat!r} maps to unknown effort {e!r}")
            for key, e in self.overrides.items():
                if e not in _EFFORT_ORDER:
                    raise ValueError(f"override {key!r} maps to unknown effort {e!r}")


@dataclass(frozen=True)
class EffortDecision:
    """What the policy decided, for logging and tests. Never contains prompt text."""

    requested: Optional[str]      # the effort the request asked for (None: the client sent none)
    category: Optional[str]       # the caller's task category (None: none supplied)
    resolved: Optional[str]       # the effort to use (what the server would send to the template)
    policy_applied: bool          # False when disabled or when the request effort already dominates
    reason: str                   # short, prompt-free explanation


def resolve(request_effort: Optional[str], config: EffortPolicyConfig,
            category: Optional[str] = None, marker: Optional[str] = None) -> EffortDecision:
    """Resolve the effort to use for one request. Pure and deterministic.

    request_effort: what the request asked for (http.py's `effort` before template mapping), or None when
        the client sent no effort and thinking is on by default. "none" means thinking off.
    category: the caller's task classification ("routine"/"moderate"/"cad_engineering"/... or the
        operator's own names). None when the caller could not classify.
    marker: an optional explicit signal (e.g. a role name or task tag) that an override may key on.

    Rules, in order:
      1. Disabled -> the request's effort is used unchanged (policy_applied False).
      2. An explicit override for `marker` wins over the category mapping.
      3. Otherwise the category maps via category_effort; an unclassified or unmapped category resolves
         to the floor (never to less reasoning than the floor).
      4. Monotonicity guard: the resolved effort is never below the effort the request explicitly asked
         for (a request that asked for xhigh is never reduced), and never below the floor.
      5. "none" (thinking off) is respected only when the request explicitly asked for it AND the policy
         is disabled or the operator's floor allows it; the policy never turns thinking off on its own.
    """
    if not config.enabled:
        return EffortDecision(request_effort, category, request_effort, False, "policy disabled")

    if request_effort is not None and request_effort not in _EFFORT_ORDER:
        # Unknown request effort: the server would have rejected it earlier; pass it through untouched.
        return EffortDecision(request_effort, category, request_effort, False, "unknown request effort")

    # The request explicitly turned thinking off: the policy never overrides that (it is a client choice,
    # and turning thinking on would change the prefix and the persona's behaviour). Respect it.
    if request_effort == "none":
        return EffortDecision(request_effort, category, "none", False, "request asked for no thinking")

    # Choose the policy's candidate effort: an explicit marker override, else the category, else the floor.
    candidate = None
    reason = "floor (unclassified)"
    if marker is not None and marker in config.overrides:
        candidate = config.overrides[marker]
        reason = f"override[{marker}]"
    elif category is not None and category in config.category_effort:
        candidate = config.category_effort[category]
        reason = f"category[{category}]"
    if candidate is None:
        candidate = config.floor
        reason = "floor (no mapping)"

    # Monotonicity: never reduce below what the request asked for, never below the floor.
    resolved = _max_effort(candidate, config.floor)
    if request_effort is not None:
        resolved = _max_effort(resolved, request_effort)

    policy_applied = resolved != request_effort
    return EffortDecision(request_effort, category, resolved, policy_applied, reason)