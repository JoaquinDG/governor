"""Adapters: wiring the governor into a real agent loop.

Two integration styles, because retrofitting and greenfield want different
shapes:

1. `run_guarded` — hand the governor your whole step loop. It records an
   Event per step, applies THROTTLE for you, and raises `GovernorPaused` /
   `GovernorHalt` when the ladder says so. Best for new code.

2. Manual reporting — call `governor.observe(Event(...))` yourself next to
   your existing provider and tool calls, then branch on
   `decision.action`. Best for retrofitting into an existing framework;
   you apply `decision.throttle` yourself, however "slow down" is spelled
   in your stack.

Both styles are equivalent as far as supervision goes: the ladder sees the
same events either way.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

from .actions import Action
from .events import TOOL_CALL, Event, canonical_args_key
from .monitor import Decision, Governor


class GovernorStop(RuntimeError):
    """Base for every way supervision hands control back to the caller.

    Always carries the `Decision`, because "why did this stop" is the only
    question anyone asks next, and an exception that answers it with a
    string forces a re-read of the trace.
    """

    def __init__(self, decision: Decision) -> None:
        self.decision = decision
        super().__init__(
            f"governor {decision.action.value.upper()} at step {decision.step}: {decision.reason}"
        )


class GovernorHalt(GovernorStop):
    """Raised when the governor kills the run."""


class GovernorPaused(GovernorStop):
    """Raised when the governor pauses the run for a human."""


@dataclass
class StepOutcome:
    """What one step of your agent produced.

    `kind` is inferred: setting `tool` makes it a tool call, otherwise a
    model call. `args` are canonicalized internally so identical calls with
    different dict ordering still match. `error` and `artifacts` are
    optional but carry real weight — `error` is what separates a retry
    storm from a busy tool, and `artifacts` is the only proof of progress
    the drift detector will accept.
    """

    text: str = ""
    tool: str = ""
    args: Mapping[str, Any] | None = None
    error: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    artifacts: Sequence[str] = ()
    kind: str | None = field(default=None)

    def to_event(self, step: int) -> Event:
        return Event(
            step=step,
            kind=self.kind or (TOOL_CALL if self.tool else "model_call"),
            text=self.text,
            tool=self.tool,
            args_key=canonical_args_key(self.args),
            error=self.error,
            input_tokens=self.input_tokens,
            output_tokens=self.output_tokens,
            cost_usd=self.cost_usd,
            artifacts=tuple(self.artifacts),
        )


def run_guarded(
    governor: Governor,
    step_fn: Callable[[int], StepOutcome | None],
    on_decision: Callable[[Decision], None] | None = None,
    apply_throttle: bool = True,
) -> int:
    """Run `step_fn(step) -> StepOutcome | None` under supervision.

    Return None from step_fn to finish normally; the step count comes back.
    Raises GovernorPaused on PAUSE and GovernorHalt on KILL — both carry
    the decision, so the caller can read the signals that caused it.

    THROTTLE is applied here (delay + reduced token budget) unless
    `apply_throttle=False`, in which case the plan is still on
    `decision.throttle` for the caller to interpret. WARN is delivered
    through `on_decision` and the trace without interrupting the loop.
    """
    step = 0
    while True:
        if governor.killed:
            raise GovernorHalt(
                Decision(Action.KILL, 1.0, "run already terminated", step, Action.KILL)
            )
        outcome = step_fn(step)
        if outcome is None:
            return step
        decision = governor.observe(outcome.to_event(step))
        if on_decision:
            on_decision(decision)
        if decision.action is Action.KILL:
            raise GovernorHalt(decision)
        if decision.action is Action.PAUSE:
            raise GovernorPaused(decision)
        if decision.action is Action.THROTTLE and apply_throttle:
            governor.throttle.apply()
        step += 1
