"""Offline demo: an agent degenerates, the governor catches it, a human decides.

No API keys, no network, no dependencies. The agent below starts out doing
real work and then falls into a tool ping-pong — the failure mode that is
hardest to see from inside the loop, because every individual step looks
reasonable.

    PYTHONPATH=src python3 examples/quickstart.py
    python3 replay.py traces/quickstart.jsonl

The second command is the point of the first: everything printed here can
be reconstructed from the trace file afterwards, by someone who wasn't
watching.
"""

from __future__ import annotations

from pathlib import Path

from governor import (
    STANDARD,
    Action,
    Governor,
    GovernorPaused,
    IncidentLog,
    StepOutcome,
    run_guarded,
)

TRACE = Path(__file__).resolve().parent.parent / "traces" / "quickstart.jsonl"

# Steps 0-3 are real work: three different files get written. From step 4 the
# agent starts alternating between two calls that undo each other — the
# classic ping-pong. Nothing here is random; the demo is the same every run.
PLAN = [
    ("read", {"path": "spec.md"}, "spec.md"),
    ("write", {"path": "draft.md"}, "draft.md"),
    ("write", {"path": "notes.md"}, "notes.md"),
    ("lint", {"path": "draft.md"}, None),
]
LOOP = [("write", {"path": "draft.md"}), ("lint", {"path": "draft.md"})]


def agent_step(i: int) -> StepOutcome:
    """One step of a simulated agent. Real work first, then a loop."""
    if i < len(PLAN):
        tool, args, artifact = PLAN[i]
        return StepOutcome(
            tool=tool,
            args=args,
            artifacts=[artifact] if artifact else [],
            input_tokens=800 + 40 * i,
            output_tokens=200,
            cost_usd=0.004,
        )
    tool, args = LOOP[(i - len(PLAN)) % 2]
    return StepOutcome(tool=tool, args=args, input_tokens=1200, output_tokens=250, cost_usd=0.006)


def main() -> int:
    TRACE.parent.mkdir(parents=True, exist_ok=True)
    TRACE.unlink(missing_ok=True)

    plug_pulled: list[str] = []
    pages: list[dict] = []
    gov = Governor(
        STANDARD,
        kill_switch=plug_pulled.append,  # your code closes the session; we just ask
        tracer=IncidentLog(TRACE),
        notifier=pages.append,
        session_id="quickstart",
    )

    print("\nGOVERNOR QUICKSTART — simulated agent, no API keys\n")

    def narrate(decision) -> None:
        if decision.action is Action.OK:
            return
        print(f"  step {decision.step:>2}  {decision.action.value.upper():<9} {decision.reason}")
        for sig in decision.tripped:
            print(
                f"            └─ {sig.detector}: {sig.message} "
                f"(value {sig.value} vs threshold {sig.threshold})"
            )

    try:
        run_guarded(gov, agent_step, on_decision=narrate)
    except GovernorPaused as paused:
        print(f"\n  run suspended at step {paused.decision.step}. Nothing has been killed.")
        cp = paused.decision.checkpoint
        print(
            f"  checkpoint holds {len(cp.events)} events, "
            f"${cp.total_cost_usd:.3f} spent, level={cp.level}"
        )
        print(f"  {len(pages)} human notification(s) emitted")

        # This is the whole "evidence, not authority" position in one line:
        # the governor got us here, and a person decides what happens next.
        print("\n  human reviews the signals above and confirms the loop is real")
        gov.terminate("operator confirmed tool ping-pong")
        print(f"  kill_switch called with: {plug_pulled[0]!r}")

    print(f"\n  trace written to {TRACE.relative_to(Path.cwd()) if TRACE.is_relative_to(Path.cwd()) else TRACE}")
    print("  reconstruct it with:  python3 replay.py traces/quickstart.jsonl\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
