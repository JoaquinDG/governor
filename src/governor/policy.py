"""Watch policies: the explicit tradeoff between safety and interruption.

Same philosophy as the sibling repos' routing and deliberation policies:
"how jumpy should the governor be?" is a product decision. It belongs in
one named, auditable object, visible in a diff, reviewable by someone who
will never read `detectors.py`.

There are no magic numbers below this file. Every threshold a detector
compares against, every rung of the ladder, every cooldown, and every
backstop is a field here.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping

# Weighted by how much a tripped signal is worth, informed by live traffic
# (see experiments/FINDINGS.md).
#
# `retry_storm` moved to the top because it caught every one of the live
# stuck sessions. `repetition` deliberately did NOT move down, even though
# it caught none of them: the finding is that it rarely *fires* against
# modern models, not that it is wrong when it does. Four near-identical
# outputs in a row is still a runaway, and discounting the evidence would
# make the detector worse at the one case it does catch. What changed
# instead is the documentation, which used to present it as the primary
# defense.
DEFAULT_WEIGHTS: dict[str, float] = {
    "distress": 1.0,
    "retry_storm": 1.0,
    "repetition": 1.0,
    "tool_loop": 0.95,
    "oscillation": 0.9,
    "empty_output": 0.9,
    "context_bloat": 0.8,
    "velocity": 0.7,
    "drift": 0.6,
}

# Detectors listed here can flag, but can never escalate the ladder past
# WARN and never contribute to a kill. Advisory status is a statement about
# how much we trust the *proxy*, not about how bad the failure would be.
DEFAULT_ADVISORY: frozenset[str] = frozenset({"drift"})


@dataclass(frozen=True)
class DetectorThresholds:
    """Every number the detectors compare against, in one place.

    Grouped by detector, named for what they measure rather than how they
    are used, so a threshold can be tuned from an incident trace without
    reading the detector that consumes it.
    """

    # repetition: near-duplicate model outputs, back to back
    repetition_similarity: float = 0.85
    repetition_consecutive: int = 3
    shingle_size: int = 5

    # tool_loop: identical call repeated with no error to justify it
    tool_loop_repeat: int = 3
    tool_loop_window: int = 12

    # retry_storm: identical call *and* identical failure, repeated, and
    # dominating the window rather than sprinkled through it. The ratio was
    # added after a live run: a vendor having a bad afternoon produced four
    # scattered 503s in a twelve-step session that was otherwise productive,
    # and the count alone escalated it to PAUSE.
    retry_storm_repeat: int = 3
    retry_storm_window: int = 12
    retry_storm_min_failure_ratio: float = 0.5

    # oscillation: A B A B / A B C A B C state cycles
    oscillation_max_period: int = 3
    oscillation_min_cycles: int = 2

    # context_bloat: geometric prompt growth with nothing to show for it
    bloat_growth: float = 1.8
    bloat_consecutive: int = 3
    bloat_min_tokens: int = 200

    # velocity: token burn rate over a sliding window
    velocity_window: int = 5
    velocity_max_tokens: int = 20_000

    # empty_output: reasoning models billing output tokens and returning no
    # text. Observed live at 2500 and again at 4000 tokens with zero
    # characters emitted, which blinds every text-based detector at once.
    empty_output_min_tokens: int = 200
    empty_output_consecutive: int = 3

    # drift: spend accumulating while no new work targets appear (advisory)
    drift_window: int = 12
    drift_min_progress: int = 1
    drift_min_tokens: int = 4_000


@dataclass(frozen=True)
class GovernorPolicy:
    """Ladder thresholds, scoring behavior, cooldowns, and static backstops.

    - Thresholds map the risk score to ladder rungs.
    - `kill_after_consecutive` requires *sustained* criticality: one spike
      pauses; sustained spikes kill. Backstop breaches bypass this.
      Distress calls never reach it at all; see `monitor.py`.
    - `decay` cools the score when signals stop, so a transient burst
      can't haunt a run forever.
    - `warn_cooldown` / `throttle_cooldown` are the hysteresis: a rung is
      only given up after that many consecutive healthy observations, and
      only one rung at a time. Without them the ladder flaps.
    - `require_human_for_kill` (default True): the governor recommends,
      the human executes. Unattended deployments flip this and accept the
      false-positive risk explicitly.
    - Backstops (steps / cost / wall time) are the floor, not the primary
      defense. Behavioral detection catches loops; backstops catch
      everything else, including detector bugs.
    """

    name: str = "custom"

    # ladder thresholds
    warn_at: float = 0.40
    throttle_at: float = 0.60
    pause_at: float = 0.75
    kill_at: float = 0.90
    kill_after_consecutive: int = 2

    # scoring
    decay: float = 0.60
    weights: Mapping[str, float] = field(default_factory=lambda: dict(DEFAULT_WEIGHTS))
    advisory: frozenset[str] = DEFAULT_ADVISORY
    detectors: DetectorThresholds = field(default_factory=DetectorThresholds)

    # hysteresis: consecutive healthy observations required to step down
    warn_cooldown: int = 2
    throttle_cooldown: int = 3

    # what THROTTLE actually does, when the caller uses the built-in hook
    throttle_delay_seconds: float = 2.0
    throttle_token_factor: float = 0.5

    # human authority
    require_human_for_kill: bool = True

    # bookkeeping
    history_window: int = 60
    trace_healthy_every: int = 10  # sample rate for healthy-signal records

    # suppressions: tools that legitimately repeat identical calls (polling,
    # heartbeat checks). Named per deployment, never guessed.
    polling_tools: frozenset[str] = frozenset()

    # static backstops: the outermost floor, not the defense
    max_steps: int = 500
    max_cost_usd: float = 5.0
    max_wall_seconds: float = 1800.0


GENTLE = GovernorPolicy(
    name="gentle",
    warn_at=0.50,
    throttle_at=0.70,
    pause_at=0.85,
    kill_at=0.95,
    kill_after_consecutive=3,
    decay=0.50,
    warn_cooldown=1,
    throttle_cooldown=2,
    # For interactive, human-at-the-keyboard sessions: the human is already
    # watching, so the governor only speaks up when it's very sure, and
    # forgives quickly.
)

STANDARD = GovernorPolicy(name="standard")

PARANOID = GovernorPolicy(
    name="paranoid",
    warn_at=0.30,
    throttle_at=0.45,
    pause_at=0.60,
    kill_at=0.75,
    kill_after_consecutive=1,
    decay=0.70,
    warn_cooldown=3,
    throttle_cooldown=4,
    require_human_for_kill=False,
    max_steps=300,
    max_cost_usd=2.0,
    # For unattended production runs: PAUSE is just a slow KILL when nobody
    # is there to resume, so PARANOID kills on sustained score breaches and
    # accepts the false-positive cost. It still never auto-kills on a
    # distress call; that path is human-only under every policy.
)
