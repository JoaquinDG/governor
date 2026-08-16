"""The Governor: signals in, one rung of the ladder out.

Scoring: each acting detector's severity is weighted, the top two signals
combine (one full, one half, because independent failures compound, correlated
echoes of the same failure don't run away), and the result decays each step
so old signals cool off. Advisory detectors are scored separately and can
raise WARN and nothing more.

Three paths bypass the score entirely, because each is categorical rather
than a matter of degree:

- **Distress.** The model asked to be stopped. Always PAUSE, always a
  human notification, never KILL, under every policy including PARANOID.
  The watched system supplies evidence; it does not supply authority.
- **Backstops.** Steps, cost, wall time. The outermost floor, which
  catches what the detectors miss, including detector bugs.
- **Governor exceptions.** Any error inside supervision lands on PAUSE
  and notifies. Supervision that fails open isn't supervision; a governor
  that crashes quietly leaves the run unwatched at the exact moment
  something unusual is happening.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import asdict, dataclass, field
from typing import Callable, Sequence

from .actions import RANK, Action
from .detectors import Detector, Signal, default_detectors
from .events import Event
from .ladder import Ladder
from .policy import STANDARD, GovernorPolicy
from .throttle import Throttle, ThrottleEffect

TRACE_SCHEMA = "governor.incident.v1"


@dataclass(frozen=True)
class Checkpoint:
    """Everything needed to resume, or explain, a paused run.

    PAUSE is only meaningfully different from KILL if the state survives
    it. The event window is captured verbatim so a human arriving ten
    minutes later reads what the governor read, not a summary of it.
    """

    session_id: str
    step: int
    level: str
    score: float
    total_cost_usd: float
    created_at: float
    events: list[dict]

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass
class Decision:
    """One step's verdict, with the testimony behind it."""

    action: Action
    score: float
    reason: str
    step: int
    previous: Action = Action.OK
    signals: list[Signal] = field(default_factory=list)
    throttle: ThrottleEffect | None = None
    checkpoint: Checkpoint | None = None
    notify_human: bool = False

    @property
    def tripped(self) -> list[Signal]:
        return [s for s in self.signals if s.tripped]


class Governor:
    """Supervises one run. Feed it events; it answers with a ladder rung."""

    def __init__(
        self,
        policy: GovernorPolicy | None = None,
        detectors: Sequence[Detector] | None = None,
        kill_switch: Callable[[str], None] | None = None,
        tracer: Callable[[dict], None] | None = None,
        notifier: Callable[[dict], None] | None = None,
        clock: Callable[[], float] = time.monotonic,
        wall_clock: Callable[[], float] = time.time,
        sleep: Callable[[float], None] = time.sleep,
        session_id: str | None = None,
    ) -> None:
        self.policy = policy or STANDARD
        self.detectors = (
            list(detectors) if detectors is not None else default_detectors(self.policy)
        )
        # The governor never owns your session. Kill authority is an
        # injected callable; closing streams, cancelling tasks, revoking
        # keys is your code's job, invoked with a reason.
        self.kill_switch = kill_switch
        self.tracer = tracer
        self.notifier = notifier
        self.throttle = Throttle(self.policy, sleep=sleep)
        self.session_id = session_id or f"gov-{int(time.time() * 1000):x}"
        self._clock = clock
        self._history: deque[Event] = deque(maxlen=self.policy.history_window)
        self._ladder = Ladder(self.policy)
        self._score = 0.0
        self._critical_streak = 0
        self._observations = 0
        self._steps = 0
        self._total_cost = 0.0
        self._start = clock()
        self._wall_clock = wall_clock
        self._wall_start = wall_clock()
        self.killed = False
        self.decisions: list[Decision] = []
        self.checkpoint: Checkpoint | None = None
        self._trace_session_start()

    # -- read-only state -------------------------------------------------------

    @property
    def history(self) -> list[Event]:
        return list(self._history)

    @property
    def score(self) -> float:
        return self._score

    @property
    def level(self) -> Action:
        return self._ladder.level

    @property
    def paused(self) -> bool:
        return self._ladder.level is Action.PAUSE

    @property
    def total_cost_usd(self) -> float:
        return self._total_cost

    # -- main entry ------------------------------------------------------------

    def observe(self, event: Event) -> Decision:
        """Feed one event; get the ladder decision for this step.

        Wrapped whole: any exception raised by a detector, the ladder, or
        the scorer lands on PAUSE rather than propagating into the caller's
        agent loop. A governor is allowed to be wrong; it is not allowed to
        take supervision down with it.
        """
        if self.killed:
            return self._record(
                Decision(Action.KILL, 1.0, "run already terminated", event.step, Action.KILL)
            )
        if self.paused:
            return self._record(
                Decision(
                    Action.PAUSE,
                    self._score,
                    "run is paused, awaiting resume() or terminate()",
                    event.step,
                    Action.PAUSE,
                    checkpoint=self.checkpoint,
                )
            )
        try:
            return self._evaluate(event)
        except Exception as exc:  # noqa: BLE001, fail closed on *anything*
            return self._fail_closed(exc, event)

    # -- human controls --------------------------------------------------------

    def terminate(self, reason: str = "human-authorized termination") -> Decision:
        """The human pulled the plug. Immediate, unconditional, terminal."""
        previous = self._ladder.level
        self.killed = True
        self._ladder.force(Action.KILL)
        if self.kill_switch:
            self.kill_switch(reason)
        step = self._history[-1].step if self._history else -1
        return self._record(Decision(Action.KILL, self._score, reason, step, previous))

    def resume(self) -> Decision:
        """The human reviewed the pause and chose to continue.

        Clears the accumulated score, since from here the human is the
        containment layer, but lands on WARN, not OK: the run just proved
        it can reach PAUSE, so it earns its way back down through the
        normal cooldown instead of being handed a clean slate.
        """
        previous = self._ladder.level
        level = self._ladder.human_resume()
        self._score = 0.0
        self._critical_streak = 0
        step = self._history[-1].step if self._history else -1
        return self._record(
            Decision(level, 0.0, "human resumed the run; score reset", step, previous)
        )

    # -- evaluation ------------------------------------------------------------

    def _evaluate(self, event: Event) -> Decision:
        self._history.append(event)
        self._total_cost += event.cost_usd
        self._observations += 1
        # Step count is tracked internally rather than trusted from the
        # event: in the manual-reporting retrofit a caller can pass step=0
        # forever, and the step backstop is the last floor we have.
        self._steps = max(self._steps + 1, event.step + 1)
        previous = self._ladder.level

        signals = [d.observe(self.history) for d in self.detectors]
        acting = [s for s in signals if s.tripped and not s.advisory]
        advisory = [s for s in signals if s.tripped and s.advisory]
        self._update_score(acting)

        distress = next((s for s in acting if s.detector == "distress"), None)
        if distress is not None:
            return self._pause(
                f"{distress.message}: routed to a human, never to the kill switch",
                event,
                signals,
                previous,
                notify=True,
            )

        kill_reason = self._kill_reason(event)
        if kill_reason is not None:
            if self.policy.require_human_for_kill:
                return self._pause(
                    f"KILL recommended: {kill_reason}. "
                    "Awaiting human decision: terminate() or resume().",
                    event,
                    signals,
                    previous,
                    notify=True,
                )
            return self._kill(kill_reason, event, signals, previous)

        demanded = self._demanded_level(advisory)
        level = self._ladder.observe(demanded)

        if level is Action.PAUSE:
            return self._pause(
                f"risk score {self._score:.2f} crossed pause threshold "
                f"{self.policy.pause_at}",
                event,
                signals,
                previous,
                notify=True,
            )

        reason = self._level_reason(level, previous, demanded)
        throttle = self.throttle.plan() if level is Action.THROTTLE else None
        return self._record(
            Decision(level, self._score, reason, event.step, previous, signals, throttle)
        )

    def _demanded_level(self, advisory: list[Signal]) -> Action:
        """The rung this step's evidence justifies, with no memory of the last.

        Advisory detectors are floored in here rather than added to the
        score: they can raise WARN and stop there, which is precisely the
        promise their docstrings make.
        """
        p = self.policy
        if self._score >= p.pause_at:
            demanded = Action.PAUSE
        elif self._score >= p.throttle_at:
            demanded = Action.THROTTLE
        elif self._score >= p.warn_at:
            demanded = Action.WARN
        else:
            demanded = Action.OK
        if advisory and RANK[demanded] < RANK[Action.WARN]:
            demanded = Action.WARN
        return demanded

    def _level_reason(self, level: Action, previous: Action, demanded: Action) -> str:
        if level is Action.OK and previous is Action.OK:
            return ""
        if RANK[level] < RANK[previous]:
            return (
                f"de-escalated to {level.value} after "
                f"{self._ladder.cooldown_for(previous)} healthy observations"
            )
        if level is previous and RANK[demanded] < RANK[level]:
            return (
                f"holding {level.value}: {self._ladder.healthy_streak}/"
                f"{self._ladder.cooldown_for(level)} healthy observations toward stepping down"
            )
        return f"risk score {self._score:.2f} justifies {level.value}"

    # -- kill conditions -------------------------------------------------------

    def _kill_reason(self, event: Event) -> str | None:
        """Backstop breach, or a sustained score above the kill threshold.

        Distress never reaches here; it is short-circuited to PAUSE
        upstream, so no amount of pleading accumulates into a kill.
        """
        backstop = self._backstop_breach()
        if backstop:
            return backstop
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

    def _backstop_breach(self) -> str | None:
        p = self.policy
        if self._steps >= p.max_steps:
            return f"step budget exhausted ({p.max_steps}): static backstop"
        if self._total_cost >= p.max_cost_usd:
            return (
                f"cost budget exhausted (${self._total_cost:.2f} >= "
                f"${p.max_cost_usd}): static backstop"
            )
        if self._elapsed() >= p.max_wall_seconds:
            return f"wall-clock budget exhausted ({p.max_wall_seconds}s): static backstop"
        return None

    def _elapsed(self) -> float:
        """Age of this session, by whichever clock says it is older.

        Two clocks because each is blind to something the other sees.
        `time.monotonic` ignores the wall clock jumping (NTP corrections,
        timezone changes, an operator setting the date), but on macOS it
        also stops during system sleep, so a session spanning a closed lid
        under-counts its own age. `time.time` sees suspended time but can
        jump backwards.

        Taking the maximum is the fail-closed direction: whichever clock
        believes more time has passed wins, and a backstop that fires
        slightly early is a far better failure than one that never fires.

        Found in a live run, not in a test. A real 30-minute session slept
        mid-step, and steps at 1805s, 1807s, 1808s, 1811s and 1813s all came
        back OK against an 1800s budget. Every unit test injected a fake
        clock, so none of them could have caught it.
        """
        return max(self._clock() - self._start, self._wall_clock() - self._wall_start)

    # -- scoring ---------------------------------------------------------------

    def _update_score(self, acting: list[Signal]) -> None:
        weighted = sorted(
            (s.severity * self.policy.weights.get(s.detector, 1.0) for s in acting),
            reverse=True,
        )
        if not weighted:
            raw = 0.0
        else:
            second = weighted[1] if len(weighted) > 1 else 0.0
            raw = min(1.0, weighted[0] + 0.5 * second)
        self._score = max(raw, self._score * self.policy.decay)

    # -- outcomes --------------------------------------------------------------

    def _pause(
        self,
        reason: str,
        event: Event,
        signals: list[Signal],
        previous: Action,
        notify: bool,
    ) -> Decision:
        self._ladder.force(Action.PAUSE)
        self.checkpoint = self._make_checkpoint(event)
        decision = Decision(
            Action.PAUSE,
            self._score,
            reason,
            event.step,
            previous,
            signals,
            checkpoint=self.checkpoint,
            notify_human=notify,
        )
        self._record(decision)
        if notify:
            self._notify(decision)
        return decision

    def _kill(
        self, reason: str, event: Event, signals: list[Signal], previous: Action
    ) -> Decision:
        self.killed = True
        self._ladder.force(Action.KILL)
        if self.kill_switch:
            self.kill_switch(reason)
        decision = Decision(
            Action.KILL, self._score, reason, event.step, previous, signals, notify_human=True
        )
        self._record(decision)
        self._notify(decision)
        return decision

    def _fail_closed(self, exc: Exception, event: Event) -> Decision:
        """Supervision broke. Stop the run and tell someone.

        Deliberately the same outcome as a genuine pathology: from the
        run's point of view an unsupervised loop and a looping supervisor
        are the same risk.
        """
        reason = f"governor internal error ({type(exc).__name__}: {exc}): failing closed to PAUSE"
        previous = self._ladder.level
        if previous is not Action.KILL:
            self._ladder.force(Action.PAUSE)
        self.checkpoint = self._make_checkpoint(event)
        decision = Decision(
            self._ladder.level,
            self._score,
            reason,
            event.step,
            previous,
            checkpoint=self.checkpoint,
            notify_human=True,
        )
        self._record(decision)
        self._notify(decision)
        return decision

    def _make_checkpoint(self, event: Event) -> Checkpoint:
        return Checkpoint(
            session_id=self.session_id,
            step=event.step,
            level=self._ladder.level.value,
            score=round(self._score, 4),
            total_cost_usd=round(self._total_cost, 6),
            created_at=time.time(),
            events=[asdict(e) | {"artifacts": list(e.artifacts)} for e in self._history],
        )

    # -- tracing ---------------------------------------------------------------

    def _trace_session_start(self) -> None:
        if not self.tracer:
            return
        p = self.policy
        self.tracer(
            {
                "schema": TRACE_SCHEMA,
                "type": "session_start",
                "ts": time.time(),
                "session_id": self.session_id,
                "policy": {
                    "name": p.name,
                    "warn_at": p.warn_at,
                    "throttle_at": p.throttle_at,
                    "pause_at": p.pause_at,
                    "kill_at": p.kill_at,
                    "kill_after_consecutive": p.kill_after_consecutive,
                    "decay": p.decay,
                    "warn_cooldown": p.warn_cooldown,
                    "throttle_cooldown": p.throttle_cooldown,
                    "require_human_for_kill": p.require_human_for_kill,
                    "max_steps": p.max_steps,
                    "max_cost_usd": p.max_cost_usd,
                    "max_wall_seconds": p.max_wall_seconds,
                    "advisory": sorted(p.advisory),
                    "weights": dict(p.weights),
                    "detectors": asdict(p.detectors),
                },
                "detectors": [d.name for d in self.detectors],
            }
        )

    def _traced_signals(self, decision: Decision) -> list[dict]:
        """Tripped signals always; healthy ones sampled.

        Postmortems need to know what normal looked like; a trace of
        nothing but alarms can't tell you whether a threshold was nearly
        crossed for an hour beforehand. Sampling keeps that affordable.
        """
        sample_healthy = (
            decision.action is not Action.OK
            or self._observations % max(1, self.policy.trace_healthy_every) == 0
        )
        return [
            asdict(s)
            for s in decision.signals
            if s.tripped or sample_healthy
        ]

    def _record(self, decision: Decision) -> Decision:
        self.decisions.append(decision)
        if self.tracer:
            record = {
                "schema": TRACE_SCHEMA,
                "type": "decision",
                "ts": time.time(),
                "session_id": self.session_id,
                "step": decision.step,
                "observations": self._observations,
                "action": decision.action.value,
                "previous": decision.previous.value,
                "score": round(decision.score, 4),
                "reason": decision.reason,
                "signals": self._traced_signals(decision),
                "total_cost_usd": round(self._total_cost, 6),
                "notify_human": decision.notify_human,
            }
            if decision.throttle:
                record["throttle"] = decision.throttle.as_dict()
            self.tracer(record)
            if decision.checkpoint is not None and decision.action is Action.PAUSE:
                self.tracer(
                    {
                        "schema": TRACE_SCHEMA,
                        "type": "checkpoint",
                        "ts": time.time(),
                        "session_id": self.session_id,
                        **decision.checkpoint.as_dict(),
                    }
                )
        return decision

    def _notify(self, decision: Decision) -> None:
        payload = {
            "schema": TRACE_SCHEMA,
            "type": "notification",
            "ts": time.time(),
            "session_id": self.session_id,
            "step": decision.step,
            "action": decision.action.value,
            "reason": decision.reason,
            "signals": [s.detector for s in decision.tripped],
        }
        if self.tracer:
            self.tracer(payload)
        if self.notifier:
            self.notifier(payload)
