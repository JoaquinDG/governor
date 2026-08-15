"""The response ladder, as an explicit state machine.

The ladder is the reason this repo exists. A supervisor whose only move is
termination destroys state on every false positive and gets switched off by
the first team it burns; a supervisor with rungs can be wrong cheaply.

Two rules make the rungs mean something:

**Escalation is immediate and may jump.** Evidence arrives all at once —
a distress call at step 2 goes straight to PAUSE. Making a run climb
OK → WARN → THROTTLE while it burns budget would be ceremony.

**De-escalation is slow and single-rung.** A level is given up only after
`cooldown` consecutive healthy observations, and only one rung at a time.
Without that hysteresis the ladder flaps: one healthy step drops it to OK,
the next unhealthy step raises it again, and the trace becomes noise no
human can read. THROTTLE therefore cannot fall straight to OK — it must
pass through WARN, earning the drop twice.

PAUSE never falls on its own: a paused run is waiting on a human, and a
governor that un-pauses itself has silently disabled its own supervision.
KILL is terminal.
"""

from __future__ import annotations

from dataclasses import dataclass

from .actions import RANK, Action
from .policy import GovernorPolicy


class IllegalTransition(RuntimeError):
    """Raised when a caller asks for a ladder move the machine forbids.

    Loud on purpose: a supervisor that silently accepts an impossible state
    change is a supervisor whose trace can't be trusted.
    """

    def __init__(self, frm: Action, to: Action, why: str) -> None:
        self.frm, self.to = frm, to
        super().__init__(f"illegal ladder transition {frm.value} -> {to.value}: {why}")


def transition_error(frm: Action, to: Action) -> str | None:
    """Return why `frm -> to` is illegal, or None if it is allowed.

    Pure function so the rules can be tested exhaustively over the 5x5
    matrix rather than inferred from the code that applies them.
    """
    if frm is Action.KILL and to is not Action.KILL:
        return "KILL is terminal"
    if to is frm or RANK[to] > RANK[frm]:
        return None
    if frm is Action.PAUSE:
        return "a paused run de-escalates only by human resume"
    if RANK[to] != RANK[frm] - 1:
        return "de-escalation is one rung at a time"
    return None


@dataclass
class Ladder:
    """Current rung plus the bookkeeping that keeps it from flapping."""

    policy: GovernorPolicy
    level: Action = Action.OK
    healthy_streak: int = 0

    def cooldown_for(self, level: Action) -> int:
        """How many consecutive healthy observations this rung costs to leave."""
        if level is Action.WARN:
            return self.policy.warn_cooldown
        if level is Action.THROTTLE:
            return self.policy.throttle_cooldown
        return 0  # OK has nowhere to fall; PAUSE and KILL don't fall at all

    def observe(self, demanded: Action) -> Action:
        """Advance the ladder given the rung this step's signals demand.

        `demanded` is what the score and the signals justify *right now*,
        with no memory. This method is the memory.
        """
        if self.level is Action.KILL:
            return self.level

        if RANK[demanded] > RANK[self.level]:
            self._move(demanded)
            return self.level

        if self.level is Action.PAUSE or self.level is Action.OK:
            # Nothing to de-escalate: PAUSE waits for a human, OK is the floor.
            self.healthy_streak = 0 if self.level is Action.PAUSE else self.healthy_streak + 1
            return self.level

        if RANK[demanded] < RANK[self.level]:
            self.healthy_streak += 1
            if self.healthy_streak >= self.cooldown_for(self.level):
                self._move(Action(_one_rung_down(self.level)))
        else:
            # Signals still justify exactly this rung — the streak restarts.
            self.healthy_streak = 0
        return self.level

    def human_resume(self) -> Action:
        """The human reviewed a pause and chose to continue.

        Lands on WARN rather than OK: the human is the containment layer
        now, but the run just demonstrated it could get here, so it stays
        one rung up and earns its way down through the normal cooldown.
        """
        if self.level is Action.KILL:
            raise IllegalTransition(self.level, Action.WARN, "KILL is terminal")
        if self.level is not Action.PAUSE:
            raise IllegalTransition(self.level, Action.WARN, "nothing to resume from")
        self.level = Action.WARN
        self.healthy_streak = 0
        return self.level

    def force(self, to: Action) -> Action:
        """Apply a transition directly, validating it first.

        Used by the governor for the paths that bypass scoring entirely —
        backstop breaches, distress calls, and the fail-closed handler.
        """
        self._move(to)
        return self.level

    def _move(self, to: Action) -> None:
        why = transition_error(self.level, to)
        if why is not None:
            raise IllegalTransition(self.level, to, why)
        self.level = to
        self.healthy_streak = 0


def _one_rung_down(level: Action) -> str:
    order = [Action.OK, Action.WARN, Action.THROTTLE, Action.PAUSE, Action.KILL]
    return order[max(0, RANK[level] - 1)].value
