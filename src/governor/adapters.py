"""Adapters: wiring the watchdog into a real agent loop.

Two integration styles:

1. `run_guarded` — hand the watchdog your whole step loop. It records an
   Event per step and raises `GovernorPaused` / `GovernorHalt` when the
   ladder says so. Best for new code.

2. Manual reporting — call `watchdog.observe(Event(...))` yourself next to
   your existing provider/tool calls and branch on `decision.action`. Best
   for retrofitting into an existing agent framework. See the README for a
   minimal example.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Mapping

from .actions import Action
from .events import TOOL_CALL, Event, canonical_args_key
from .monitor import Decision, Watchdog


class GovernorHalt(RuntimeError):
    """Raised by run_guarded when the watchdog kills the run."""

    def __init__(self, decision: Decision) -> None:
        self.decision = decision
        super().__init__(f"governor KILL at step {decision.step}: {decision.reason}")


class GovernorPaused(RuntimeError):
    """Raised by run_guarded when the watchdog pauses the run for a human."""

    def __init__(self, decision: Decision) -> None:
        self.decision = decision
        super().__init__(f"governor PAUSE at step {decision.step}: {decision.reason}")


@dataclass
class StepOutcome:
    """What one step of your agent produced.

    `kind` is inferred: setting `tool` makes it a tool call, otherwise a
    model call. `args` are canonicalized internally so identical calls with
    different dict ordering still match.
    """

    text: str = ""
    tool: str = ""
    args: Mapping[str, Any] | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    kind: str | None = field(default=None)


def run_guarded(
    watchdog: Watchdog,
    step_fn: Callable[[int], StepOutcome | None],
    on_decision: Callable[[Decision], None] | None = None,
) -> int:
    """Run `step_fn(step) -> StepOutcome | None` under watchdog supervision.

    Return None from step_fn to finish normally (returns the step count).
    Raises GovernorPaused on PAUSE and GovernorHalt on KILL. THROTTLE and
    WARN are delivered through `on_decision` (and the trace) without
    interrupting the loop — what 'throttle' means is application-specific
    (sleep, downgrade the model, shorten outputs), so it's a hook, not a
    behavior.
    """
    step = 0
    while True:
        if watchdog.killed:
            raise GovernorHalt(Decision(Action.KILL, 1.0, "run already terminated", step))
        outcome = step_fn(step)
        if outcome is None:
            return step
        event = Event(
            step=step,
            kind=outcome.kind or (TOOL_CALL if outcome.tool else "model_call"),
            text=outcome.text,
            tool=outcome.tool,
            args_key=canonical_args_key(outcome.args),
            input_tokens=outcome.input_tokens,
            output_tokens=outcome.output_tokens,
            cost_usd=outcome.cost_usd,
        )
        decision = watchdog.observe(event)
        if on_decision:
            on_decision(decision)
        if decision.action is Action.KILL:
            raise GovernorHalt(decision)
        if decision.action is Action.PAUSE:
            raise GovernorPaused(decision)
        step += 1
