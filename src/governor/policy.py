"""Watch policies: the explicit tradeoff between safety and interruption.

Same philosophy as any routing/quality policy: 'how jumpy should the
kill switch be?' is a product decision. It should live in one named,
auditable object — visible in a diff, not scattered across call sites.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping

DEFAULT_WEIGHTS: dict[str, float] = {
    "distress": 1.0,
    "repetition": 1.0,
    "tool_loop": 0.9,
    "oscillation": 0.9,
    "context_bloat": 0.8,
    "velocity": 0.7,
    "stall": 0.6,
}


@dataclass(frozen=True)
class WatchPolicy:
    """Ladder thresholds, scoring behavior, and static backstops.

    - Thresholds map the risk score to ladder rungs.
    - `kill_after_consecutive` requires *sustained* criticality: one spike
      pauses; sustained spikes kill. Distress calls and backstop breaches
      bypass this.
    - `decay` lets the score cool off when signals stop, so a transient
      burst can't haunt a run forever.
    - `require_human_for_kill` (default True): the watchdog recommends,
      the human executes. Unattended deployments flip this and accept the
      false-positive risk explicitly.
    - Backstops (steps / cost / wall time) are the floor, not the primary
      defense. Behavioral detection catches loops; backstops catch
      everything else, including detector bugs.
    """

    name: str = "custom"
    warn_at: float = 0.40
    throttle_at: float = 0.60
    pause_at: float = 0.75
    kill_at: float = 0.90
    kill_after_consecutive: int = 2
    decay: float = 0.60
    require_human_for_kill: bool = True
    history_window: int = 60
    weights: Mapping[str, float] = field(default_factory=lambda: dict(DEFAULT_WEIGHTS))
    # static backstops
    max_steps: int = 500
    max_cost_usd: float = 5.0
    max_wall_seconds: float = 1800.0


GENTLE = WatchPolicy(
    name="gentle",
    warn_at=0.50,
    throttle_at=0.70,
    pause_at=0.85,
    kill_at=0.95,
    kill_after_consecutive=3,
    decay=0.50,
    # For interactive, human-at-the-keyboard sessions: the human is already
    # watching, so the watchdog only speaks up when it's very sure.
)

STANDARD = WatchPolicy(name="standard")

PARANOID = WatchPolicy(
    name="paranoid",
    warn_at=0.30,
    throttle_at=0.45,
    pause_at=0.60,
    kill_at=0.75,
    kill_after_consecutive=1,
    decay=0.70,
    require_human_for_kill=False,
    max_steps=300,
    max_cost_usd=2.0,
    # For unattended production runs: PAUSE is just a slow KILL when nobody
    # is there to resume, so PARANOID kills immediately and accepts the
    # false-positive cost.
)
