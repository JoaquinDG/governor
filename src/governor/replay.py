"""Reconstruct an incident from its trace file, and nothing else.

The claim the trace format makes is that an incident is replayable from
the file alone — no live process, no source checkout of the run, no
memory of what the thresholds were that day. This module is how that claim
gets checked: it reads only the JSONL and prints a timeline a human can
argue with.

Every escalation line shows the signals that carried it, with the value
and threshold that produced each verdict. If a line ever reads "score
crossed a threshold" without naming what moved, the trace is under-
specified and this renderer is the thing that will notice.
"""

from __future__ import annotations

import sys
from pathlib import Path

from .tracing import read_trace

_BAR = "─" * 78


def _fmt_signal(sig: dict) -> str:
    mark = "!" if sig.get("verdict") == "tripped" else " "
    tag = " (advisory)" if sig.get("advisory") else ""
    value, threshold = sig.get("value"), sig.get("threshold")
    return (
        f"   {mark} {sig.get('detector','?'):<14} "
        f"value={value:<8} threshold={threshold:<8}{tag} {sig.get('message','')}"
    )


def render(path: str | Path, show_healthy: bool = False) -> int:
    """Print the incident timeline. Returns a process exit code."""
    records = list(read_trace(path))
    if not records:
        print(f"no records in {path}")
        return 1

    start = next((r for r in records if r.get("type") == "session_start"), None)
    decisions = [r for r in records if r.get("type") == "decision"]
    checkpoints = [r for r in records if r.get("type") == "checkpoint"]
    notes = [r for r in records if r.get("type") == "notification"]

    print(f"\nGOVERNOR INCIDENT REPLAY — {path}")
    print(_BAR)
    if start:
        p = start.get("policy", {})
        print(f"session   {start.get('session_id','?')}   schema {start.get('schema','?')}")
        print(
            f"policy    {p.get('name','?')}  "
            f"warn {p.get('warn_at')} / throttle {p.get('throttle_at')} / "
            f"pause {p.get('pause_at')} / kill {p.get('kill_at')}"
        )
        print(
            f"          cooldowns warn={p.get('warn_cooldown')} "
            f"throttle={p.get('throttle_cooldown')}  "
            f"human-confirms-kill={p.get('require_human_for_kill')}  "
            f"advisory={','.join(p.get('advisory', [])) or 'none'}"
        )
        print(f"detectors {', '.join(start.get('detectors', []))}")
    else:
        print("(no session_start record — policy thresholds unknown for this replay)")
    print(_BAR)

    for rec in decisions:
        changed = rec.get("action") != rec.get("previous")
        if not changed and rec.get("action") == "ok" and not show_healthy:
            continue
        arrow = f"{rec.get('previous','?')} -> {rec.get('action','?')}" if changed else rec.get("action", "?")
        print(
            f"step {rec.get('step'):>4}  score {rec.get('score'):<6}  {arrow:<20} "
            f"${rec.get('total_cost_usd', 0):.4f}"
        )
        if rec.get("reason"):
            print(f"          {rec['reason']}")
        for sig in rec.get("signals", []):
            if sig.get("verdict") == "tripped" or show_healthy:
                print(_fmt_signal(sig))
        if rec.get("throttle"):
            t = rec["throttle"]
            print(f"   . throttle        delay={t.get('delay_seconds')}s budget={t.get('token_budget')}")

    print(_BAR)
    for cp in checkpoints:
        print(
            f"checkpoint at step {cp.get('step')}: level={cp.get('level')} "
            f"score={cp.get('score')} cost=${cp.get('total_cost_usd', 0):.4f} "
            f"({len(cp.get('events', []))} events preserved for resume)"
        )
    for n in notes:
        print(f"notified human at step {n.get('step')}: {n.get('reason')}")

    final = decisions[-1] if decisions else {}
    print(
        f"\n{len(decisions)} decisions, {len(checkpoints)} checkpoint(s), "
        f"{len(notes)} notification(s); final action: {final.get('action','?')}"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    show_healthy = "--all" in args
    args = [a for a in args if a != "--all"]
    if not args:
        print("usage: python3 replay.py <trace.jsonl> [--all]")
        return 2
    return render(args[0], show_healthy=show_healthy)


if __name__ == "__main__":
    raise SystemExit(main())
