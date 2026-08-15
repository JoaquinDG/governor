"""What THROTTLE actually does.

The rung is only worth having if something happens when you reach it.
Two levers, both harness-agnostic and both configured in the policy:

- **delay** — insert a pause before the next step. A loop spinning at
  machine speed is the whole problem; slowing it converts "burned $40
  before anyone noticed" into "burned $4 and someone noticed".
- **token budget reduction** — hand the caller a smaller ceiling for the
  next step. A run that can't spend as much can't spiral as fast.

Neither lever cancels the run, and neither requires the governor to know
anything about your provider. Applying them is opt-in: `run_guarded` calls
`Throttle.apply()` for you, while callers integrating manually read
`decision.throttle` and decide what "slow down" means in their stack.
`sleep` is injected so tests exercise the real path in microseconds.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable

from .policy import GovernorPolicy


@dataclass(frozen=True)
class ThrottleEffect:
    """The concrete slowdown applied (or offered) for one step."""

    delay_seconds: float
    token_budget: int | None
    applied: bool = False

    def as_dict(self) -> dict:
        return {
            "delay_seconds": self.delay_seconds,
            "token_budget": self.token_budget,
            "applied": self.applied,
        }


@dataclass
class Throttle:
    """Applies the policy's throttle levers, and counts how often it did."""

    policy: GovernorPolicy
    sleep: Callable[[float], None] = time.sleep
    applications: int = field(default=0, init=False)

    def plan(self, token_budget: int | None = None) -> ThrottleEffect:
        """Describe the slowdown without performing it."""
        reduced = (
            int(token_budget * self.policy.throttle_token_factor)
            if token_budget is not None
            else None
        )
        return ThrottleEffect(self.policy.throttle_delay_seconds, reduced)

    def apply(self, token_budget: int | None = None) -> ThrottleEffect:
        """Perform the slowdown: sleep now, return the reduced budget."""
        effect = self.plan(token_budget)
        if effect.delay_seconds > 0:
            self.sleep(effect.delay_seconds)
        self.applications += 1
        return ThrottleEffect(effect.delay_seconds, effect.token_budget, applied=True)
