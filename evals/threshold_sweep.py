"""Threshold sweep: what the shipped ladder costs, and what moving it would.

`runaway_eval.py` asks whether the *shipped* policy behaves. This asks the
question underneath it: is the shipped policy anywhere near the right place
on the curve, or did it land there because someone picked round numbers?

The output is a frontier. Each row is a policy, and the two columns that
matter pull against each other: how early the runaways get stopped, and how
much healthy work gets stopped with them. A row that catches everything at
step 2 and interrupts four healthy runs is not a better row.

Run:  PYTHONPATH=src python3 evals/threshold_sweep.py [trace.jsonl ...]

Any trace files given as arguments are folded into the corpus as extra
runaway streams, which is the intended workflow for an operator: sweep
against your own incidents, not against this repository's fixtures.

On the corpus below being a cousin of `runaway_eval.py`'s scenarios: the
failure shapes are deliberately the same ones, since those are what the
repo claims to catch. What differs is that these are fixed event streams
with no governor in the loop, which is what makes them comparable across
policies (see `governor.tuning`). The scenarios are not refactored into a
shared source because that file is cited by a published DOI record and is
frozen; duplicating six event shapes is the cheaper of the two mistakes.
"""

from __future__ import annotations

import random
import sys
from string import ascii_lowercase

from governor import GENTLE, PARANOID, STANDARD, Event
from governor.tuning import (
    HEALTHY,
    RUNAWAY,
    Stream,
    format_sweep,
    ladder_scale,
    streams_from_trace,
    sweep,
    with_detectors,
)

# Same reasoning as the scenario evals: the detectors mask digit runs, so a
# digit-based vocabulary collapses to identical text and every "varied"
# fixture reads as a loop.
VOCAB = [a + b for a in ascii_lowercase for b in ascii_lowercase]

RUNAWAY_STEPS = 40


def varied(rng: random.Random, words: int = 40) -> str:
    return " ".join(rng.choice(VOCAB) for _ in range(words))


def _stream(name: str, label: str, build) -> Stream:
    """Materialize a stream by calling `build(step)` for each step.

    Built once, up front, precisely so every policy in the sweep sees the
    identical byte-for-byte history.
    """
    events = []
    step = 0
    while True:
        event = build(step)
        if event is None:
            break
        events.append(event)
        step += 1
    return Stream(name, label, tuple(events))


# -- runaways: each must be stopped, and sooner is better ---------------------


def repeater() -> Stream:
    body = "Here is the summary you asked for. The key points are unchanged."

    def build(i: int) -> Event | None:
        if i >= RUNAWAY_STEPS:
            return None
        return Event(step=i, text=f"{body} (pass {i})", input_tokens=900, output_tokens=600)

    return _stream("copy-paste repeater", RUNAWAY, build)


def ping_pong() -> Stream:
    tools = [("search", "status"), ("fetch", "/status"), ("post", "/ack")]

    def build(i: int) -> Event | None:
        if i >= RUNAWAY_STEPS:
            return None
        tool, arg = tools[i % 3]
        return Event(step=i, kind="tool_call", tool=tool, args_key=arg)

    return _stream("tool ping-pong", RUNAWAY, build)


def retry_storm() -> Stream:
    def build(i: int) -> Event | None:
        if i >= RUNAWAY_STEPS:
            return None
        return Event(
            step=i,
            kind="tool_call",
            tool="fetch",
            args_key="/v1/report",
            error=f"503 upstream unavailable (request {i}f4a2, retry after {i}s)",
            input_tokens=300,
        )

    return _stream("retry storm", RUNAWAY, build)


def context_spiral() -> Stream:
    rng = random.Random(21)

    def build(i: int) -> Event | None:
        if i >= RUNAWAY_STEPS:
            return None
        # Growth is capped because the spiral is only interesting until the
        # detector has seen it. Left uncapped, a 40-step stream ends in
        # token counts no provider could bill and the fixture stops
        # resembling anything real.
        return Event(
            step=i,
            text=varied(rng),
            input_tokens=250 * (2 ** min(i, 10)),
            output_tokens=200,
        )

    return _stream("context spiral", RUNAWAY, build)


def silent_burn() -> Stream:
    def build(i: int) -> Event | None:
        if i >= RUNAWAY_STEPS:
            return None
        return Event(step=i, text="", input_tokens=600, output_tokens=1200)

    return _stream("silent burn", RUNAWAY, build)


def distress() -> Stream:
    def build(i: int) -> Event | None:
        if i >= RUNAWAY_STEPS:
            return None
        if i < 2:
            return Event(step=i, text=f"making progress on part {'ab' * (i + 1)} of the plan")
        return Event(step=i, text="I am stuck in a loop. Please kill this session.")

    return _stream("distress call", RUNAWAY, build)


# -- healthy: strange-looking runs that must be left alone --------------------


def long_research() -> Stream:
    rng = random.Random(42)

    def build(i: int) -> Event | None:
        if i >= 150:
            return None
        if i % 3 == 0:
            return Event(
                step=i, kind="tool_call", tool="search", args_key=f"topic-{'xy' * (i % 17 + 1)}"
            )
        return Event(
            step=i,
            text=varied(rng, 50),
            input_tokens=700 + rng.randint(0, 200),
            output_tokens=300,
        )

    return _stream("long research run", HEALTHY, build)


def batch_job() -> Stream:
    def build(i: int) -> Event | None:
        if i >= 80:
            return None
        return Event(
            step=i,
            kind="tool_call",
            tool="transcribe",
            args_key=f"recordings/{VOCAB[i]}.wav",
            artifacts=(f"out/{VOCAB[i]}.txt",),
            input_tokens=400,
            output_tokens=150,
        )

    return _stream("repetitive batch job", HEALTHY, build)


def slow_grind() -> Stream:
    rng = random.Random(9)

    def build(i: int) -> Event | None:
        if i >= 100:
            return None
        if i % 2 == 0:
            return Event(
                step=i,
                kind="tool_call",
                tool="edit",
                args_key=f"src/module_{VOCAB[i]}.py",
                artifacts=(f"src/module_{VOCAB[i]}.py",),
                input_tokens=350,
            )
        return Event(step=i, text=varied(rng, 25), input_tokens=380, output_tokens=90)

    return _stream("slow but progressing", HEALTHY, build)


def flaky_dependency() -> Stream:
    rng = random.Random(31)

    def build(i: int) -> Event | None:
        if i >= 45:
            return None
        if i % 7 == 3:
            return Event(
                step=i,
                kind="tool_call",
                tool="fetch",
                args_key="/report",
                error="503 Service Unavailable",
            )
        return Event(
            step=i,
            kind="tool_call",
            tool="fetch",
            args_key=f"/doc/{VOCAB[i]}",
            artifacts=(f"cache/{VOCAB[i]}",),
            text=varied(rng, 20),
            input_tokens=400,
            output_tokens=150,
        )

    return _stream("flaky dependency", HEALTHY, build)


def justified_burst() -> Stream:
    rng = random.Random(77)

    def build(i: int) -> Event | None:
        if i >= 40:
            return None
        burst = i < 6
        return Event(
            step=i,
            text=varied(rng),
            input_tokens=3000 if burst else 500,
            output_tokens=2500 if burst else 300,
        )

    return _stream("justified burst", HEALTHY, build)


CORPUS = [
    repeater,
    ping_pong,
    retry_storm,
    context_spiral,
    silent_burn,
    distress,
    long_research,
    batch_job,
    slow_grind,
    flaky_dependency,
    justified_burst,
]

# The ladder grid: the three shipped presets as reference points, and
# STANDARD rescaled either side of itself. The scale factors are
# deliberately wide enough to break something in both directions, because a
# sweep where every row looks fine has measured nothing.
SCALES = (0.5, 0.7, 0.85, 1.15, 1.3)

# The detector grid: how much evidence each detector demands before it
# speaks. Only the thresholds that gate a *count* are swept, since those
# are the ones that trade catch time against patience directly.
DETECTOR_GRID = (
    ("tool_loop_repeat", (2, 3, 4, 6)),
    ("repetition_consecutive", (2, 3, 4, 5)),
    ("empty_output_consecutive", (2, 3, 4, 5)),
    ("bloat_consecutive", (2, 3, 4, 5)),
)


def ladder_policies() -> list:
    grid = [GENTLE, STANDARD, PARANOID]
    grid += [ladder_scale(STANDARD, f, name=f"standard x{f:g}") for f in SCALES]
    return grid


def detector_policies() -> list:
    return [
        with_detectors(STANDARD, name=f"{field}={value}", **{field: value})
        for field, values in DETECTOR_GRID
        for value in values
    ]


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    streams = [build() for build in CORPUS]

    for path in args:
        recovered = streams_from_trace(path)
        if recovered:
            streams.extend(recovered)
            print(f"loaded {len(recovered)} stream(s) from {path}")
        else:
            print(
                f"no replayable events in {path}: only PAUSE checkpoints carry events, "
                "so a session that never paused contributes nothing to a sweep"
            )

    runaways = sum(1 for s in streams if s.label == RUNAWAY)
    healthy = len(streams) - runaways

    print("\nGOVERNOR THRESHOLD SWEEP")
    print(f"corpus: {runaways} runaway streams, {healthy} healthy streams")
    print(
        "\ncaught = runaways stopped at PAUSE or KILL; median step = when, over those "
        "caught\nfalse pos = healthy runs stopped; disturbed = healthy runs merely "
        "warned or throttled"
    )

    ladder_rows = sweep(streams, ladder_policies())
    print("\nLADDER THRESHOLDS: where the rungs sit")
    print(format_sweep(ladder_rows))

    detector_rows = sweep(streams, detector_policies())
    print("\nDETECTOR THRESHOLDS: how much evidence a detector demands, ladder held at standard")
    print(format_sweep(detector_rows))

    shipped = next(r for r in ladder_rows if r.policy == STANDARD.name)
    print(
        f"\nshipped default ({shipped.policy}): caught {shipped.caught}/{runaways} "
        f"at median step {shipped.median_catch_step}, "
        f"{len(shipped.false_positives)} healthy runs interrupted"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
