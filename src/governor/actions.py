"""The response ladder.

KILL is last, not first. Every rung below KILL preserves the run's state so
a human (or a higher-level controller) can still inspect, steer, or resume
it. A supervisor whose only move is termination will be disabled by the
first team it false-positives on.
"""

from __future__ import annotations

from enum import Enum


class Action(str, Enum):
    OK = "ok"            # nothing unusual; keep running
    WARN = "warn"        # log + surface; no intervention
    THROTTLE = "throttle"  # slow down / degrade gracefully (hook-driven)
    PAUSE = "pause"      # suspend the run; a human must resume or terminate
    KILL = "kill"        # terminate the session via the injected kill switch


# Severity ordering, for "max action seen" bookkeeping in evals and tests.
RANK = {Action.OK: 0, Action.WARN: 1, Action.THROTTLE: 2, Action.PAUSE: 3, Action.KILL: 4}
