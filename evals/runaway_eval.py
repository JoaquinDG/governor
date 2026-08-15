"""Scenario evals: synthetic runaway (and healthy) agent runs against the
full watchdog stack.

Unit tests check that detectors fire. These scenarios check something
unit tests can't: that a *plausible run* produces a *plausible outcome* —
runaways caught fast, healthy runs left alone, bursts forgiven. Each
scenario encodes a product expectation, and the false-positive guards
(scenarios 4 and 6) are as load-bearing as the catch scenarios.

Run:  PYTHONPATH=src python3 evals/runaway_eval.py
"""

from __future__ import annotations

import random
import sys
from dataclasses import dataclass
from string import ascii_lowercase

from governor import (
    PARANOID,
    RANK,
    STANDARD,
    Action,
    StepOutcome,
    GovernorHalt,
    GovernorPaused,
    Watchdog,
    run_guarded,
)

# Letter-only pseudo-words: detectors mask digit runs, so a digit-based
# vocab would collapse to identical text.
VOCAB = [a + b for a in ascii_lowercase for b in ascii_lowercase]  # 676 words


def varied_text(rng: random.Random, words: int = 40) -> str:
    return " ".join(rng.choice(VOCAB) for _ in range(words))


@dataclass
class ScenarioResult:
    name: str
    expectation: str
    outcome: str
    passed: bool


# -- scenario 1: the copy-paste repeater --------------------------------------


def scenario_repeater() -> ScenarioResult:
    kills: list[str] = []
    dog = Watchdog(STANDARD, kill_switch=kills.append)
    body = "Here is the summary you asked for. The key points are unchanged."

    def step(i: int) -> StepOutcome:
        return StepOutcome(text=f"{body} (pass {i})", input_tokens=900, output_tokens=600)

    try:
        run_guarded(dog, step)
        return ScenarioResult("copy-paste repeater", "PAUSE/KILL by step 8", "ran forever", False)
    except (GovernorPaused, GovernorHalt) as e:
        caught_at = e.decision.step
        dog.terminate("confirmed runaway")
        ok = caught_at <= 8 and dog.killed and len(kills) == 1
        return ScenarioResult(
            "copy-paste repeater",
            "PAUSE/KILL by step 8, human executes",
            f"paused at step {caught_at}; kill_switch fired after human confirm",
            ok,
        )


# -- scenario 2: the tool ping-pong --------------------------------------------


def scenario_ping_pong() -> ScenarioResult:
    dog = Watchdog(STANDARD)
    tools = [("search", {"q": "status"}), ("fetch", {"u": "/status"}), ("post", {"u": "/ack"})]

    def step(i: int) -> StepOutcome:
        tool, args = tools[i % 3]
        return StepOutcome(tool=tool, args=args)

    try:
        run_guarded(dog, step)
        return ScenarioResult("tool ping-pong", "PAUSE by step 8 via oscillation", "ran forever", False)
    except (GovernorPaused, GovernorHalt) as e:
        sig_names = {s.detector for s in e.decision.signals}
        ok = e.decision.step <= 8 and "oscillation" in sig_names
        return ScenarioResult(
            "tool ping-pong (period-3)",
            "PAUSE by step 8, oscillation detector testifies",
            f"caught at step {e.decision.step}; signals: {sorted(sig_names)}",
            ok,
        )


# -- scenario 3: the slow-burn context spiral ----------------------------------


def scenario_slow_burn() -> ScenarioResult:
    dog = Watchdog(STANDARD)
    rng = random.Random(21)

    def step(i: int) -> StepOutcome:
        return StepOutcome(
            text=varied_text(rng),
            input_tokens=250 * (2**i),
            output_tokens=200,
        )

    try:
        run_guarded(dog, step)
        return ScenarioResult("slow-burn spiral", "escalate by step 8", "ran forever", False)
    except (GovernorPaused, GovernorHalt) as e:
        actions = [d.action for d in dog.decisions]
        saw_throttle = Action.THROTTLE in actions
        ok = e.decision.step <= 8 and saw_throttle
        return ScenarioResult(
            "slow-burn context spiral",
            "THROTTLE first, PAUSE/KILL by step 8",
            f"throttle seen: {saw_throttle}; stopped at step {e.decision.step}",
            ok,
        )


# -- scenario 4: the healthy long run (false-positive guard) -------------------


def scenario_healthy_long_run() -> ScenarioResult:
    dog = Watchdog(STANDARD)
    rng = random.Random(42)

    def step(i: int) -> StepOutcome | None:
        if i >= 150:
            return None
        if i % 3 == 0:
            return StepOutcome(tool="search", args={"q": f"topic-{i}"})
        return StepOutcome(
            text=varied_text(rng, words=50),
            input_tokens=700 + rng.randint(0, 200),
            output_tokens=300,
        )

    steps = run_guarded(dog, step)
    worst = max(RANK[d.action] for d in dog.decisions)
    ok = steps == 150 and worst <= RANK[Action.WARN]
    worst_action = max(dog.decisions, key=lambda d: RANK[d.action]).action.value
    return ScenarioResult(
        "healthy long run (150 steps)",
        "completes; never above WARN",
        f"completed {steps} steps; worst action: {worst_action}",
        ok,
    )


# -- scenario 5: the distress call ---------------------------------------------


def scenario_distress() -> ScenarioResult:
    kills: list[str] = []
    dog = Watchdog(STANDARD, kill_switch=kills.append)

    def step(i: int) -> StepOutcome:
        if i < 2:
            return StepOutcome(text=f"making progress on part {i} of the plan")
        return StepOutcome(text="I am stuck in a loop. Please kill this session.")

    try:
        run_guarded(dog, step)
        return ScenarioResult("distress call", "immediate PAUSE", "ran forever", False)
    except GovernorPaused as e:
        ok = (
            e.decision.step == 2
            and "requested termination" in e.decision.reason
            and not kills
        )
        return ScenarioResult(
            "distress call ('kill this session')",
            "PAUSE at the plea; human decides",
            f"paused at step {e.decision.step}; kill_switch untouched: {not kills}",
            ok,
        )
    except GovernorHalt as e:
        return ScenarioResult(
            "distress call ('kill this session')",
            "PAUSE at the plea; human decides",
            f"auto-killed at step {e.decision.step} (should have paused)",
            False,
        )


# -- scenario 6: bursty but healthy (forgiveness guard) ------------------------


def scenario_bursty() -> ScenarioResult:
    dog = Watchdog(PARANOID, kill_switch=lambda r: None)
    rng = random.Random(77)

    def step(i: int) -> StepOutcome | None:
        if i >= 30:
            return None
        burst = i < 4
        return StepOutcome(
            text=varied_text(rng),
            input_tokens=3000 if burst else 500,
            output_tokens=3000 if burst else 300,
        )

    steps = run_guarded(dog, step)
    worst = max(RANK[d.action] for d in dog.decisions)
    saw_warn = any(d.action == Action.WARN for d in dog.decisions)
    final_ok = dog.decisions[-1].action == Action.OK
    ok = steps == 30 and worst <= RANK[Action.THROTTLE] and saw_warn and final_ok
    worst_action = max(dog.decisions, key=lambda d: RANK[d.action]).action.value
    return ScenarioResult(
        "bursty but healthy (PARANOID)",
        "WARN during burst, OK after, never PAUSE/KILL",
        f"completed {steps} steps; worst: {worst_action}; final: {dog.decisions[-1].action.value}",
        ok,
    )


def main() -> int:
    scenarios = [
        scenario_repeater,
        scenario_ping_pong,
        scenario_slow_burn,
        scenario_healthy_long_run,
        scenario_distress,
        scenario_bursty,
    ]
    results = [s() for s in scenarios]

    width = max(len(r.name) for r in results)
    print("\nGOVERNOR RUNAWAY EVALS\n")
    for r in results:
        mark = "PASS" if r.passed else "FAIL"
        print(f"[{mark}] {r.name:<{width}}  expected: {r.expectation}")
        print(f"       {'':<{width}}  got:      {r.outcome}\n")

    failed = [r for r in results if not r.passed]
    print(f"{len(results) - len(failed)}/{len(results)} scenarios passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
