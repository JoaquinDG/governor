"""Offline quickstart: watch a simulated agent degenerate and get stopped.

No API keys, no network. The 'agent' is a scripted stand-in that starts
healthy and then falls into a tool ping-pong — the same shape as a real
integration, where step_fn would wrap your actual provider/tool calls.

Run:  PYTHONPATH=src python3 examples/quickstart.py
"""

from __future__ import annotations

from governor import (
    STANDARD,
    Action,
    IncidentLog,
    StepOutcome,
    GovernorPaused,
    Watchdog,
    run_guarded,
)


def simulated_agent_step(i: int) -> StepOutcome:
    """A stand-in for your real agent step: call model, maybe call a tool."""
    if i < 3:
        # healthy phase: varied outputs, modest tokens
        return StepOutcome(
            text=f"Completed subtask {i}: gathered sources, drafted section {i}.",
            input_tokens=800,
            output_tokens=400,
        )
    # ...then it degrades into a three-tool ping-pong and never notices
    tool, args = [("search", {"q": "fix"}), ("fetch", {"u": "/fix"}), ("post", {"u": "/retry"})][i % 3]
    return StepOutcome(tool=tool, args=args)


def main() -> None:
    kills: list[str] = []
    dog = Watchdog(
        STANDARD,
        kill_switch=lambda reason: kills.append(reason),  # your session.close() goes here
        tracer=IncidentLog("traces/demo.jsonl"),
    )

    def report(d):
        if d.action is not Action.OK:
            print(f"  step {d.step:>2}  {d.action.value.upper():<9} score={d.score:.2f}  {d.reason}")

    print("Running agent under governor (STANDARD policy)...\n")
    try:
        run_guarded(dog, simulated_agent_step, on_decision=report)
        print("Agent finished cleanly.")
        return
    except GovernorPaused as e:
        print(f"\n*** RUN PAUSED at step {e.decision.step} ***")
        print(f"    {e.decision.reason}")
        for s in e.decision.signals:
            print(f"    - [{s.detector}] {s.message}")

    # The human reviews the pause, agrees, and pulls the plug.
    print("\nHuman reviewed the incident log and confirmed: runaway.")
    final = dog.terminate("human confirmed: tool ping-pong, no progress")
    print(f"*** KILLED: {final.reason}")
    print(f"kill_switch invoked {len(kills)} time(s) — session closed.")
    print("\nFull decision trail written to traces/demo.jsonl")


if __name__ == "__main__":
    main()
