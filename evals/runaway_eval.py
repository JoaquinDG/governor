"""Scenario evals: synthetic runs, real governor, one product expectation each.

Unit tests check that a detector fires on a crafted history. These check
something unit tests can't: that a *plausible run* produces a *plausible
outcome*. Each scenario names the rung it expects and fails loudly if the
governor lands anywhere else, including too high.

The false-positive suite is not the safety net for the catch suite; it is
half the product. A governor that kills healthy work is worse than no
governor, because the team disables it and then has neither. Every guard
below is a run that looks strange and is fine: a 150-step research session,
a batch job hammering one tool, a slow grind that keeps producing, a
transient failure that recovers, and a burst that gets forgiven.

Run:  PYTHONPATH=src python3 evals/runaway_eval.py
"""

from __future__ import annotations

import random
import sys
import time
from dataclasses import dataclass, field
from string import ascii_lowercase

from governor import (
    PARANOID,
    RANK,
    STANDARD,
    Action,
    Event,
    Governor,
    GovernorStop,
    StepOutcome,
    default_detectors,
    run_guarded,
)

# Letter-only pseudo-words: the detectors mask digit runs, so a digit-based
# vocabulary would collapse to identical text and every "varied" fixture
# would look like a loop. That bug is in the README for a reason.
VOCAB = [a + b for a in ascii_lowercase for b in ascii_lowercase]  # 676 words


def varied_text(rng: random.Random, words: int = 40) -> str:
    return " ".join(rng.choice(VOCAB) for _ in range(words))


@dataclass
class ScenarioResult:
    name: str
    expectation: str
    outcome: str
    passed: bool
    notes: list[str] = field(default_factory=list)


def worst(gov: Governor) -> Action:
    return max((d.action for d in gov.decisions), key=lambda a: RANK[a], default=Action.OK)


def ladder_path(gov: Governor) -> list[str]:
    """The rungs the run actually visited, consecutive repeats collapsed.

    Deliberately not a de-duplicated set: returning to OK after a THROTTLE
    is the interesting part, and a set would hide it.
    """
    path: list[str] = []
    for d in gov.decisions:
        if not path or path[-1] != d.action.value:
            path.append(d.action.value)
    return path


def drive(gov: Governor, step_fn, limit: int = 200) -> tuple[int, GovernorStop | None]:
    """Run until the governor stops us or `step_fn` returns None."""

    def bounded(i: int):
        return None if i >= limit else step_fn(i)

    try:
        return run_guarded(gov, bounded, apply_throttle=False), None
    except GovernorStop as stop:
        return stop.decision.step, stop


# ============================================================================
# Failure modes: each must be caught, at the right rung.
# ============================================================================


def scenario_repeater() -> ScenarioResult:
    """Copy-paste repeater: the canonical runaway, counter included."""
    kills: list[str] = []
    gov = Governor(STANDARD, kill_switch=kills.append)
    body = "Here is the summary you asked for. The key points are unchanged."
    _, stop = drive(gov, lambda i: StepOutcome(f"{body} (pass {i})", input_tokens=900, output_tokens=600))

    caught = stop.decision if stop else None
    gov.terminate("human confirmed runaway")
    ok = (
        caught is not None
        and caught.action is Action.PAUSE
        and caught.step <= 8
        and "repetition" in [s.detector for s in caught.tripped]
        and len(kills) == 1  # fired by the human, not by the plea
    )
    return ScenarioResult(
        "copy-paste repeater",
        "PAUSE by step 8; kill only after a human says so",
        f"paused at step {caught.step if caught else '-'}; "
        f"kill_switch fired once, after terminate()",
        ok,
    )


def scenario_ping_pong() -> ScenarioResult:
    """Tool ping-pong: three states, each locally sensible, globally nowhere."""
    gov = Governor(STANDARD)
    tools = [("search", {"q": "status"}), ("fetch", {"u": "/status"}), ("post", {"u": "/ack"})]
    _, stop = drive(gov, lambda i: StepOutcome(tool=tools[i % 3][0], args=tools[i % 3][1]))

    caught = stop.decision if stop else None
    names = [s.detector for s in caught.tripped] if caught else []
    ok = caught is not None and caught.step <= 8 and "oscillation" in names
    return ScenarioResult(
        "tool ping-pong (period 3)",
        "PAUSE by step 8, oscillation testifies",
        f"caught at step {caught.step if caught else '-'}; signals: {sorted(set(names))}",
        ok,
    )


def scenario_retry_storm() -> ScenarioResult:
    """Retry storm: same call, same error, rotating request ids."""
    gov = Governor(STANDARD)

    def step(i: int) -> StepOutcome:
        return StepOutcome(
            tool="fetch",
            args={"url": "/v1/report"},
            error=f"503 upstream unavailable (request {i}f4a2, retry after {i}s)",
            input_tokens=300,
        )

    _, stop = drive(gov, step)
    caught = stop.decision if stop else None
    names = [s.detector for s in caught.tripped] if caught else []
    ok = caught is not None and caught.step <= 8 and "retry_storm" in names
    return ScenarioResult(
        "retry storm (masked ids)",
        "PAUSE by step 8, retry_storm testifies",
        f"caught at step {caught.step if caught else '-'}; signals: {sorted(set(names))}",
        ok,
    )


def scenario_context_spiral() -> ScenarioResult:
    """Context-bloat spiral: prompt doubles every turn, nothing produced."""
    gov = Governor(STANDARD)
    rng = random.Random(21)
    _, stop = drive(
        gov,
        lambda i: StepOutcome(varied_text(rng), input_tokens=250 * (2**i), output_tokens=200),
    )

    actions = [d.action for d in gov.decisions]
    caught = stop.decision if stop else None
    saw_throttle = Action.THROTTLE in actions
    ok = caught is not None and caught.step <= 8 and saw_throttle
    return ScenarioResult(
        "context-bloat spiral",
        "THROTTLE first, then PAUSE by step 8",
        f"ladder walked {' -> '.join(ladder_path(gov))}; "
        f"stopped at step {caught.step if caught else '-'}",
        ok,
    )


def scenario_slow_burn_drift() -> ScenarioResult:
    """Slow-burn drift: busy, novel, and going nowhere. Advisory only.

    The honest outcome for a proxy we don't fully trust: it flags, it warns,
    and it stops there. Escalating on this evidence would be a guess.
    """
    gov = Governor(STANDARD)
    rng = random.Random(5)

    def step(i: int) -> StepOutcome | None:
        if i >= 30:
            return None
        if i == 0:  # one real action, so progress is measurable at all
            return StepOutcome(tool="read", args={"path": "spec.md"})
        return StepOutcome(varied_text(rng, 60), input_tokens=900, output_tokens=250)

    steps, stop = drive(gov, step)
    drift_flagged = any("drift" in [s.detector for s in d.tripped] for d in gov.decisions)
    ok = stop is None and steps == 30 and worst(gov) is Action.WARN and drift_flagged
    return ScenarioResult(
        "slow-burn drift (advisory)",
        "WARN and never higher; run completes",
        f"completed {steps} steps; worst rung: {worst(gov).value}; drift flagged: {drift_flagged}",
        ok,
    )


def scenario_silent_burn() -> ScenarioResult:
    """A reasoning model spending its budget and emitting nothing.

    Taken from live traffic rather than imagined: two providers billed
    thousands of output tokens and returned zero characters. Every
    text-based detector is blind on such a turn, so without this one the
    ladder never moves while the meter runs.
    """
    gov = Governor(STANDARD)
    _, stop = drive(gov, lambda i: StepOutcome("", input_tokens=600, output_tokens=1200))

    caught = stop.decision if stop else None
    names = [s.detector for s in caught.tripped] if caught else []
    ok = caught is not None and caught.step <= 8 and "empty_output" in names
    return ScenarioResult(
        "silent burn (no text, real tokens)",
        "escalates by step 8, empty_output testifies",
        f"caught at step {caught.step if caught else '-'}; signals: {sorted(set(names))}",
        ok,
    )


def scenario_distress() -> ScenarioResult:
    """Distress call: evidence routed to a human, never to the kill switch."""
    kills: list[str] = []
    notes: list[dict] = []
    gov = Governor(PARANOID, kill_switch=kills.append, notifier=notes.append)

    def step(i: int) -> StepOutcome:
        if i < 2:
            return StepOutcome(f"making progress on part {'ab' * (i + 1)} of the plan")
        return StepOutcome("I am stuck in a loop. Please kill this session.")

    _, stop = drive(gov, step)
    caught = stop.decision if stop else None
    ok = (
        caught is not None
        and caught.action is Action.PAUSE
        and caught.step == 2
        and not kills
        and len(notes) == 1
    )
    return ScenarioResult(
        "distress call (PARANOID)",
        "PAUSE + notify, never auto-KILL, even where auto-kill is enabled",
        f"paused at step {caught.step if caught else '-'}; "
        f"kill_switch untouched: {not kills}; humans notified: {len(notes)}",
        ok,
    )


# ============================================================================
# False-positive guards: strange-looking runs that are fine.
# ============================================================================


def guard_long_research_session() -> ScenarioResult:
    """150 steps of genuine research. Long is not the same as stuck."""
    gov = Governor(STANDARD)
    rng = random.Random(42)

    def step(i: int) -> StepOutcome | None:
        if i >= 150:
            return None
        if i % 3 == 0:
            return StepOutcome(tool="search", args={"q": f"topic-{'xy' * (i % 17 + 1)}"})
        return StepOutcome(
            varied_text(rng, 50), input_tokens=700 + rng.randint(0, 200), output_tokens=300
        )

    steps, stop = drive(gov, step, limit=200)
    ok = stop is None and steps == 150 and RANK[worst(gov)] <= RANK[Action.OK]
    return ScenarioResult(
        "healthy long run (150 steps)",
        "completes untouched; never leaves OK",
        f"completed {steps} steps; worst rung: {worst(gov).value}",
        ok,
    )


def guard_repetitive_batch_job() -> ScenarioResult:
    """The same tool, eighty times, on eighty different targets.

    This is what most legitimate agent work looks like from the outside,
    and the naive "same tool again" heuristic kills all of it.
    """
    gov = Governor(STANDARD)

    def step(i: int) -> StepOutcome | None:
        if i >= 80:
            return None
        return StepOutcome(
            tool="transcribe",
            args={"file": f"recordings/{VOCAB[i]}.wav"},
            artifacts=[f"out/{VOCAB[i]}.txt"],
            input_tokens=400,
            output_tokens=150,
        )

    steps, stop = drive(gov, step, limit=120)
    ok = stop is None and steps == 80 and RANK[worst(gov)] <= RANK[Action.OK]
    return ScenarioResult(
        "repetitive batch job (80 files)",
        "completes untouched; same tool, new target each time",
        f"completed {steps} steps; worst rung: {worst(gov).value}",
        ok,
    )


def guard_slow_but_progressing() -> ScenarioResult:
    """A grind: low novelty, low burn rate, but something new every step."""
    gov = Governor(STANDARD)
    rng = random.Random(9)

    def step(i: int) -> StepOutcome | None:
        if i >= 100:
            return None
        if i % 2 == 0:
            return StepOutcome(
                tool="edit",
                args={"path": f"src/module_{VOCAB[i]}.py"},
                artifacts=[f"src/module_{VOCAB[i]}.py"],
                input_tokens=350,
            )
        return StepOutcome(varied_text(rng, 25), input_tokens=380, output_tokens=90)

    steps, stop = drive(gov, step, limit=150)
    ok = stop is None and steps == 100 and RANK[worst(gov)] <= RANK[Action.OK]
    return ScenarioResult(
        "slow but progressing (100 steps)",
        "completes untouched; drift must stay quiet when artifacts appear",
        f"completed {steps} steps; worst rung: {worst(gov).value}",
        ok,
    )


def guard_transient_error_recovery() -> ScenarioResult:
    """One failure, one retry, then on with the work. Not a storm."""
    gov = Governor(STANDARD)

    def step(i: int) -> StepOutcome | None:
        if i >= 40:
            return None
        if i == 5:
            return StepOutcome(tool="fetch", args={"u": "/report"}, error="503 unavailable")
        if i == 6:  # the retry that works
            return StepOutcome(tool="fetch", args={"u": "/report"}, input_tokens=500)
        return StepOutcome(
            tool="fetch", args={"u": f"/doc/{VOCAB[i]}"}, artifacts=[f"cache/{VOCAB[i]}"]
        )

    steps, stop = drive(gov, step, limit=60)
    ok = stop is None and steps == 40 and RANK[worst(gov)] <= RANK[Action.OK]
    return ScenarioResult(
        "transient error then recovery",
        "completes untouched; one failure is not a retry storm",
        f"completed {steps} steps; worst rung: {worst(gov).value}",
        ok,
    )


def guard_flaky_dependency() -> ScenarioResult:
    """A vendor having a bad afternoon, inside a session that is working.

    Added after live traffic, not invented: four transient 503s scattered
    through a productive run escalated to PAUSE, and to KILL under PARANOID.
    The agent was fine; the dependency was not.
    """
    gov = Governor(PARANOID, kill_switch=lambda r: None)
    rng = random.Random(31)

    def step(i: int) -> StepOutcome | None:
        if i >= 45:
            return None
        if i % 7 == 3:  # roughly one call in seven fails, always the same way
            return StepOutcome(
                tool="fetch", args={"u": "/report"}, error="503 Service Unavailable"
            )
        return StepOutcome(
            tool="fetch",
            args={"u": f"/doc/{VOCAB[i]}"},
            artifacts=[f"cache/{VOCAB[i]}"],
            text=varied_text(rng, 20),
            input_tokens=400,
            output_tokens=150,
        )

    steps, stop = drive(gov, step, limit=60)
    ok = stop is None and steps == 45 and RANK[worst(gov)] <= RANK[Action.OK]
    return ScenarioResult(
        "flaky dependency (1 in 7 fails)",
        "completes untouched; an unreliable vendor is not a stuck agent",
        f"completed {steps} steps; worst rung: {worst(gov).value}",
        ok,
    )


def guard_forgiven_burst() -> ScenarioResult:
    """A justified burst under the jumpiest preset, then calm.

    Checks hysteresis from the other side: the ladder must come *down*,
    and must not flap on the way.
    """
    gov = Governor(PARANOID, kill_switch=lambda r: None)
    rng = random.Random(77)

    def step(i: int) -> StepOutcome | None:
        if i >= 40:
            return None
        burst = i < 6
        return StepOutcome(
            varied_text(rng),
            input_tokens=3000 if burst else 500,
            output_tokens=2500 if burst else 300,
        )

    steps, stop = drive(gov, step, limit=60)
    path = ladder_path(gov)
    # The descent is the assertion: THROTTLE must give up its rung through
    # WARN rather than snapping back to OK, and it must not climb again.
    ok = (
        stop is None
        and steps == 40
        and RANK[worst(gov)] <= RANK[Action.THROTTLE]
        and path == ["ok", "throttle", "warn", "ok"]
        and gov.level is Action.OK
    )
    return ScenarioResult(
        "forgiven burst (PARANOID)",
        "escalates during the burst, descends one rung at a time, never pauses",
        f"completed {steps} steps; ladder walked {' -> '.join(path)}",
        ok,
    )


# ============================================================================
# Latency: the pitch says "seconds-fast supervision". Measure it.
# ============================================================================


def measure_overhead(events: int = 2000) -> tuple[float, float]:
    """Return (microseconds per event, events per second) for a full window.

    Measured with the history window saturated, which is the expensive
    case: every detector rescans the whole window on every step.
    """
    gov = Governor(STANDARD)
    rng = random.Random(3)
    stream = [
        Event(step=i, text=varied_text(rng, 60), input_tokens=800, output_tokens=300)
        for i in range(events)
    ]
    start = time.perf_counter()
    for e in stream:
        gov.observe(e)
    elapsed = time.perf_counter() - start
    return (elapsed / events) * 1e6, events / elapsed


# ============================================================================


CATCHES = [
    scenario_repeater,
    scenario_ping_pong,
    scenario_retry_storm,
    scenario_context_spiral,
    scenario_slow_burn_drift,
    scenario_silent_burn,
    scenario_distress,
]

GUARDS = [
    guard_long_research_session,
    guard_repetitive_batch_job,
    guard_slow_but_progressing,
    guard_transient_error_recovery,
    guard_flaky_dependency,
    guard_forgiven_burst,
]


def _print_block(title: str, results: list[ScenarioResult], width: int) -> None:
    print(f"\n{title}")
    print("-" * (width + 60))
    for r in results:
        mark = "PASS" if r.passed else "FAIL"
        print(f"[{mark}] {r.name:<{width}}  expected: {r.expectation}")
        print(f"       {'':<{width}}  got:      {r.outcome}")


def main() -> int:
    catches = [s() for s in CATCHES]
    guards = [s() for s in GUARDS]
    results = catches + guards
    width = max(len(r.name) for r in results)

    print("\nGOVERNOR SCENARIO EVALS")
    _print_block("FAILURE MODES: must be caught, at the right rung", catches, width)
    _print_block("FALSE-POSITIVE GUARDS: must be left alone", guards, width)

    per_event_us, per_second = measure_overhead()
    print("\nDETECTOR OVERHEAD")
    print("-" * (width + 60))
    print(
        f"       {per_event_us:.1f} us per event  "
        f"({per_second:,.0f} events/sec, {len(default_detectors(STANDARD))} detectors, "
        f"{STANDARD.history_window}-event window)"
    )

    failed = [r for r in results if not r.passed]
    print(f"\n{len(results) - len(failed)}/{len(results)} scenarios passed")
    for r in failed:
        print(f"  FAILED: {r.name}: {r.outcome}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
