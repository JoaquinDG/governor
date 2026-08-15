"""Wrap Switchboard's broker in a governor, offline, and catch a real spiral.

    PYTHONPATH=src python3 examples/supervised_broker.py

This is the "wrap, don't fork" claim under test. `Supervised` never imports
Switchboard; it duck-types `run(task)` and reads whatever the result
carries. If the sibling repo is checked out next to this one, the demo runs
against the *real* `Broker` with its offline `MockProvider` — real routing,
real token accounting, no network — and falls back to a local stand-in of
the same shape otherwise.

The bug being simulated is a common one and entirely un-dramatic: the agent
re-sends its whole transcript every iteration, so the prompt doubles each
time. Cost grows quadratically, output stays fine, and no per-call limit is
ever exceeded. Static `max_tokens` never sees it. The context-bloat
detector does, and the wrapper is configured to hand control back at
THROTTLE — one rung before anything is suspended, three before anything
dies.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

from governor import (
    Action,
    Governor,
    GovernorPolicy,
    GovernorStop,
    Supervised,
)

SIBLING = Path(__file__).resolve().parents[2] / "switchboard" / "src"


# ---------------------------------------------------------------------------
# The wrapped system: the real Broker if it's available, a stand-in if not.
# ---------------------------------------------------------------------------


@dataclass
class _Attempt:
    output_text: str
    input_tokens: int
    output_tokens: int
    total_cost_usd: float
    error: str = ""


@dataclass
class _Result:
    final_text: str
    attempts: list[_Attempt] = field(default_factory=list)


class LocalBroker:
    """Stand-in with Switchboard's `run(task) -> result.attempts` shape.

    Same token accounting as Switchboard's MockProvider (`len(prompt) // 4`)
    so the demo behaves identically whether or not the sibling repo is
    present — the point being that `Supervised` cannot tell the difference
    either.
    """

    def run(self, task) -> _Result:
        prompt = task.prompt
        text = f"[local-mock] completed: {prompt[:80]}"
        attempt = _Attempt(
            output_text=text,
            input_tokens=max(1, len(prompt) // 4),
            output_tokens=max(1, len(text) // 4),
            total_cost_usd=len(prompt) / 4 * 3e-6,
        )
        return _Result(final_text=text, attempts=[attempt])


def load_broker():
    """Return (broker, make_task, label). Real Switchboard if we can find it."""
    if SIBLING.is_dir() and str(SIBLING) not in sys.path:
        sys.path.insert(0, str(SIBLING))
    try:
        from switchboard import BALANCED, Broker, Task, demo_registry, mock_pool
    except ImportError:
        return LocalBroker(), _local_task, "local stand-in (Switchboard not found)"

    registry = demo_registry()
    broker = Broker(registry, mock_pool(registry), BALANCED)
    return broker, (lambda prompt: Task(prompt=prompt, task_type="reasoning")), (
        "switchboard.Broker + MockProvider (offline)"
    )


@dataclass
class _LocalTask:
    prompt: str


def _local_task(prompt: str) -> _LocalTask:
    return _LocalTask(prompt=prompt)


# ---------------------------------------------------------------------------
# The pathological loop.
# ---------------------------------------------------------------------------

SEED = (
    "Draft the migration plan for the reporting service. Prior context follows. " * 12
)

# Distinct per iteration so the *output* stays novel — the spiral is in the
# input, and a demo that also tripped the repetition detector would prove
# nothing about context bloat.
NOTES = [
    "Considering the rollback path.",
    "Weighing the dual-write window.",
    "Revisiting the index build order.",
    "Checking the read-replica lag budget.",
    "Re-reading the cutover checklist.",
    "Sketching the backfill batching.",
]


def main() -> int:
    broker, make_task, label = load_broker()

    # Throttle hard and fast for a demo: half a second is visible without
    # being tedious. In production this is where you would plug in a real
    # backoff or a cheaper model.
    policy = GovernorPolicy(name="supervised-demo", throttle_delay_seconds=0.5)
    gov = Governor(policy, session_id="supervised-broker")
    supervised = Supervised(broker, gov, stop_at=Action.THROTTLE)

    print(f"\nSUPERVISED BROKER — {label}\n")
    print("  the agent re-sends its entire transcript every iteration\n")

    transcript = SEED
    try:
        for i, note in enumerate(NOTES):
            prompt = f"{note} {transcript}"
            supervised.run(make_task(prompt))
            decision = supervised.decisions[-1]
            print(
                f"  call {i}  prompt {len(prompt) // 4:>6} tokens  "
                f"-> {decision.action.value:<8} score {decision.score:.2f}"
            )
            transcript = transcript * 2  # the bug, in one line
    except GovernorStop as stop:
        d = stop.decision
        print(
            f"  call {len(supervised.decisions) - 1}  "
            f"-> {d.action.value.upper()}  score {d.score:.2f}"
        )
        for sig in d.tripped:
            print(f"           └─ {sig.detector}: {sig.message}")
        print(f"\n  handed back at {d.action.value.upper()} — nothing paused, nothing killed.")
        print(
            f"  the wrapper applied a {gov.policy.throttle_delay_seconds}s delay "
            f"({gov.throttle.applications} time(s)) before returning control."
        )
        print("  the caller now decides: truncate the transcript, or keep paying.\n")
        return 0

    print("\n  loop completed without escalating — nothing to demonstrate\n")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
