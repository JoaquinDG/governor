"""The Watchdog: signals in, one of five actions out.

Scoring: each detector's severity is weighted, the top two signals combine
(one full, one half — independent failures compound, correlated echoes of
the same failure don't run away), and the result decays each step so old
signals cool off. The ladder maps score to action; kill conditions
additionally include distress calls and static backstop breaches.

Human authority is explicit: with `require_human_for_kill` (default), a
kill condition produces PAUSE with a recommendation. The human then calls
`terminate()` (pull the plug) or `resume()` (take responsibility and
continue — score resets, because the human is now the containment).
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import asdict, dataclass, field
from typing import Callable, Sequence

from .actions import Action
from .detectors import Detector, Signal, default_detectors
from .events import Event
from .policy import STANDARD, WatchPolicy


@dataclass
class Decision:
    action: Action
    score: float
    reason: str
    step: int
    signals: list[Signal] = field(default_factory=list)


class Watchdog:
    def __init__(
        self,
        policy: WatchPolicy | None = None,
        detectors: Sequence[Detector] | None = None,
        kill_switch: Callable[[str], None] | None = None,
        tracer: Callable[[dict], None] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.policy = policy or STANDARD
        self.detectors = list(detectors) if detectors is not None else default_detectors()
        # The watchdog never owns your session. Kill authority is an
        # injected callable — closing streams, cancelling tasks, revoking
        # keys is your code's job, invoked with a reason.
        self.kill_switch = kill_switch
        self.tracer = tracer
        self._clock = clock
        self._history: deque[Event] = deque(maxlen=self.policy.history_window)
        self._score = 0.0
        self._critical_streak = 0
        self._total_cost = 0.0
        self._start = clock()
        self.paused = False
        self.killed = False
        self.decisions: list[Decision] = []

    @property
    def history(self) -> list[Event]:
        return list(self._history)

    @property
    def score(self) -> float:
        return self._score

    @property
    def total_cost_usd(self) -> float:
        return self._total_cost

    # -- main entry ----------------------------------------------------------

    def observe(self, event: Event) -> Decision:
        """Feed one event; get the ladder decision for this step."""
        if self.killed:
            return self._record(Decision(Action.KILL, 1.0, "run already terminated", event.step))

        self._history.append(event)
        self._total_cost += event.cost_usd
        signals = [s for d in self.detectors if (s := d.observe(list(self._history))) is not None]
        self._update_score(signals)

        kill_reason = self._kill_reason(event, signals)
        if kill_reason is not None:
            if self.policy.require_human_for_kill:
                self.paused = True
                return self._record(
                    Decision(
                        Action.PAUSE,
                        self._score,
                        f"KILL recommended — {kill_reason}. "
                        "Awaiting human decision: terminate() or resume().",
                        event.step,
                        signals,
                    )
                )
            return self._kill(kill_reason, event, signals)

        p = self.policy
        if self._score >= p.pause_at:
            self.paused = True
            decision = Decision(
                Action.PAUSE,
                self._score,
                f"risk score {self._score:.2f} crossed pause threshold {p.pause_at}",
                event.step,
                signals,
            )
        elif self._score >= p.throttle_at:
            decision = Decision(
                Action.THROTTLE,
                self._score,
                f"risk score {self._score:.2f} crossed throttle threshold {p.throttle_at}",
                event.step,
                signals,
            )
        elif self._score >= p.warn_at:
            decision = Decision(
                Action.WARN,
                self._score,
                f"risk score {self._score:.2f} crossed warn threshold {p.warn_at}",
                event.step,
                signals,
            )
        else:
            decision = Decision(Action.OK, self._score, "", event.step, signals)
        return self._record(decision)

    # -- human controls --------------------------------------------------------

    def terminate(self, reason: str = "human-authorized termination") -> Decision:
        """The human pulled the plug. Immediate, unconditional."""
        self.killed = True
        if self.kill_switch:
            self.kill_switch(reason)
        step = self._history[-1].step if self._history else -1
        return self._record(Decision(Action.KILL, self._score, reason, step))

    def resume(self) -> None:
        """The human reviewed and chose to continue.

        Resets score and critical streak: after a human look, the human is
        the containment layer until the score rebuilds from fresh signals.
        """
        self.paused = False
        self._score = 0.0
        self._critical_streak = 0

    # -- internals -------------------------------------------------------------

    def _kill_reason(self, event: Event, signals: list[Signal]) -> str | None:
        backstop = self._backstop_breach(event)
        if backstop:
            return backstop
        for s in signals:
            if s.detector == "distress":
                return s.message + " — model requested termination"
        if self._score >= self.policy.kill_at:
            self._critical_streak += 1
        else:
            self._critical_streak = 0
        if self._critical_streak >= self.policy.kill_after_consecutive:
            return (
                f"risk score stayed at/above kill threshold ({self.policy.kill_at}) "
                f"for {self._critical_streak} consecutive steps"
            )
        return None

    def _backstop_breach(self, event: Event) -> str | None:
        p = self.policy
        if event.step + 1 >= p.max_steps:
            return f"step budget exhausted ({p.max_steps}) — static backstop"
        if self._total_cost >= p.max_cost_usd:
            return (
                f"cost budget exhausted (${self._total_cost:.2f} >= "
                f"${p.max_cost_usd}) — static backstop"
            )
        if self._clock() - self._start >= p.max_wall_seconds:
            return f"wall-clock budget exhausted ({p.max_wall_seconds}s) — static backstop"
        return None

    def _update_score(self, signals: list[Signal]) -> None:
        weighted = sorted(
            (s.severity * self.policy.weights.get(s.detector, 1.0) for s in signals),
            reverse=True,
        )
        if not weighted:
            raw = 0.0
        else:
            second = weighted[1] if len(weighted) > 1 else 0.0
            raw = min(1.0, weighted[0] + 0.5 * second)
        self._score = max(raw, self._score * self.policy.decay)

    def _kill(self, reason: str, event: Event, signals: list[Signal]) -> Decision:
        self.killed = True
        if self.kill_switch:
            self.kill_switch(reason)
        return self._record(Decision(Action.KILL, self._score, reason, event.step, signals))

    def _record(self, decision: Decision) -> Decision:
        self.decisions.append(decision)
        if self.tracer:
            self.tracer(
                {
                    "ts": time.time(),
                    "step": decision.step,
                    "action": decision.action.value,
                    "score": round(decision.score, 4),
                    "reason": decision.reason,
                    "signals": [asdict(s) for s in decision.signals],
                    "total_cost_usd": self._total_cost,
                }
            )
        return decision
