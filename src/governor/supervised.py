"""Wrap, don't fork.

`Supervised` puts a governor around something that already exists. It
duck-types deliberately: anything exposing `run(task)` qualifies —
Switchboard's `Broker` is the case this was written against, but nothing
here imports it, and nothing here knows what a `Task` is.

The alternative — forking the runner to thread supervision through it — is
how safety layers rot. The wrapper can be added to a system on Friday and
removed on Monday, which is the only version of a safety layer teams
actually adopt.

The extractor is the one place that touches the wrapped object's shape, and
it is a parameter. The default understands two conventions and gives up
loudly on neither: results carrying an `attempts` list (Switchboard's
shape, one event per model attempt, errors and token counts included) and
plain results with some text on them.
"""

from __future__ import annotations

from typing import Any, Callable, Sequence

from .actions import RANK, Action
from .adapters import GovernorHalt, GovernorPaused, GovernorStop, StepOutcome
from .monitor import Decision, Governor


def extract_outcomes(result: Any) -> list[StepOutcome]:
    """Turn one wrapped `run()` result into the events the governor reads.

    Every field is read defensively with `getattr`: the point of the
    wrapper is that it survives the wrapped system changing shape, and a
    supervisor that raises AttributeError on an unfamiliar result has
    failed at its one job.
    """
    attempts = getattr(result, "attempts", None)
    if isinstance(attempts, Sequence) and attempts:
        return [
            StepOutcome(
                text=getattr(a, "output_text", "") or "",
                error=getattr(a, "error", "") or "",
                input_tokens=int(getattr(a, "input_tokens", 0) or 0),
                output_tokens=int(getattr(a, "output_tokens", 0) or 0),
                cost_usd=float(getattr(a, "total_cost_usd", 0.0) or 0.0),
            )
            for a in attempts
        ]
    for attr in ("final_text", "text", "output_text"):
        text = getattr(result, attr, None)
        if isinstance(text, str):
            return [
                StepOutcome(
                    text=text,
                    cost_usd=float(getattr(result, "total_cost_usd", 0.0) or 0.0),
                )
            ]
    return [StepOutcome(text=str(result))]


class Supervised:
    """A governor wrapped around any object with a `run(task)` method.

    `stop_at` is the rung this wrapper treats as fatal for the caller —
    PAUSE by default. An unattended pipeline that would rather abandon a
    task than pay for a degraded one can set it to THROTTLE: the ladder
    still climbs the same way, but the wrapper hands control back sooner.
    Lowering it does not make the governor jumpier, only this caller.
    """

    def __init__(
        self,
        inner: Any,
        governor: Governor,
        extract: Callable[[Any], list[StepOutcome]] = extract_outcomes,
        stop_at: Action = Action.PAUSE,
        apply_throttle: bool = True,
    ) -> None:
        if not callable(getattr(inner, "run", None)):
            raise TypeError(f"{type(inner).__name__} has no callable run() to supervise")
        self.inner = inner
        self.governor = governor
        self.extract = extract
        self.stop_at = stop_at
        self.apply_throttle = apply_throttle
        self.decisions: list[Decision] = []
        self._step = 0

    def run(self, task: Any) -> Any:
        """Run the wrapped call, then feed what it produced to the governor.

        Supervision happens *after* the call, not instead of it: the
        governor's job is to notice the pattern across calls, and it needs
        the call to have happened to see one. Raises `GovernorPaused` /
        `GovernorHalt` once the ladder reaches `stop_at`, carrying the
        decision so the caller can read the signals rather than guess.
        """
        self._guard_before()
        result = self.inner.run(task)
        for outcome in self.extract(result):
            decision = self.governor.observe(outcome.to_event(self._step))
            self._step += 1
            self.decisions.append(decision)
            if decision.action is Action.THROTTLE and self.apply_throttle:
                self.governor.throttle.apply()
            if RANK[decision.action] >= RANK[self.stop_at]:
                raise self._stop(decision)
        return result

    def _guard_before(self) -> None:
        gov = self.governor
        if gov.killed:
            raise GovernorHalt(
                Decision(Action.KILL, gov.score, "run already terminated", self._step, Action.KILL)
            )
        if gov.paused:
            raise GovernorPaused(
                Decision(
                    Action.PAUSE,
                    gov.score,
                    "run is paused — awaiting resume() or terminate()",
                    self._step,
                    Action.PAUSE,
                    checkpoint=gov.checkpoint,
                )
            )

    @staticmethod
    def _stop(decision: Decision) -> GovernorStop:
        if decision.action is Action.KILL:
            return GovernorHalt(decision)
        if decision.action is Action.PAUSE:
            return GovernorPaused(decision)
        # A caller that set stop_at below PAUSE asked to be handed control
        # early; that isn't a pause, and calling it one would lie in the
        # exception type as well as the trace.
        return GovernorStop(decision)
