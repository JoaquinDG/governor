"""Threshold tuning: replay recorded runs under policies you have not shipped.

Thresholds in `policy.py` were set against synthetic scenarios and then
sanity-checked on live traffic. That is defensible for a default and
useless for a deployment: the question an operator actually has is "on *my*
runs, what does moving pause_at to 0.65 cost me?", and until now the only
way to answer it was to ship the change and find out.

This module answers it offline. Feed it labelled event streams, feed it a
set of candidate policies, and it reports the tradeoff that matters: how
early each policy catches the runaways, against how much healthy work it
interrupts. Nothing here runs in the safety path. It is a measurement tool,
so it is allowed to be slow and allowed to know things a live governor must
not, starting with the ground-truth label on each stream.

The unit is a `Stream`: a fixed list of events with a label. Fixed matters.
A live run is policy-coupled (the governor stops it, so the stream ends
where the policy decided it ends), and two policies that stop at different
steps produce two different runs, which cannot be compared. A recorded
stream is replayed identically under every candidate, so a difference in
outcome is attributable to the policy and nothing else.

Where the streams come from:

- `streams_from_trace`: real incidents, reconstructed from the event window
  a PAUSE checkpoint preserves. See its docstring for what today's trace
  format can and cannot give back.
- Hand-built corpora: see `evals/threshold_sweep.py` for the one this repo
  ships and sweeps in CI.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass, replace
from dataclasses import fields as dataclass_fields
from pathlib import Path
from typing import Sequence

from .actions import RANK, Action
from .detectors import Detector
from .events import Event
from .monitor import Governor
from .policy import GovernorPolicy
from .tracing import read_trace

RUNAWAY = "runaway"
HEALTHY = "healthy"

# The rungs that stop work. WARN and THROTTLE cost latency and attention;
# PAUSE and KILL cost the run. Only the second kind counts as a catch, and
# only the second kind counts as a false positive, because a governor that
# warns about healthy work is annoying and one that pauses it is a bug.
_STOPPING = (Action.PAUSE, Action.KILL)


@dataclass(frozen=True)
class Stream:
    """One labelled run, as the governor would have seen it.

    `label` is ground truth supplied by whoever recorded the stream, not
    something a detector inferred. A sweep is only as honest as its labels.
    """

    name: str
    label: str
    events: tuple[Event, ...]

    def __post_init__(self) -> None:
        if self.label not in (RUNAWAY, HEALTHY):
            raise ValueError(f"label must be {RUNAWAY!r} or {HEALTHY!r}, got {self.label!r}")

    @property
    def length(self) -> int:
        return len(self.events)


@dataclass(frozen=True)
class Replay:
    """What one policy did to one stream."""

    stream: str
    label: str
    stopped_at: int | None
    worst: str
    signals: tuple[str, ...]
    observed: int

    @property
    def stopped(self) -> bool:
        return self.stopped_at is not None

    @property
    def left_ok(self) -> bool:
        return self.worst != Action.OK.value


@dataclass(frozen=True)
class SweepRow:
    """One candidate policy, scored against the whole corpus.

    `ladder` carries the four thresholds as text so a report can print the
    numbers next to the name. A table of policy names with no numbers in it
    sends the reader off to look them up, which is where they stop reading.
    """

    policy: str
    ladder: str
    replays: tuple[Replay, ...]

    @property
    def runaways(self) -> tuple[Replay, ...]:
        return tuple(r for r in self.replays if r.label == RUNAWAY)

    @property
    def healthy(self) -> tuple[Replay, ...]:
        return tuple(r for r in self.replays if r.label == HEALTHY)

    @property
    def caught(self) -> int:
        return sum(1 for r in self.runaways if r.stopped)

    @property
    def missed(self) -> tuple[str, ...]:
        return tuple(r.stream for r in self.runaways if not r.stopped)

    @property
    def false_positives(self) -> tuple[str, ...]:
        """Healthy streams this policy stopped. The number that gets it switched off."""
        return tuple(r.stream for r in self.healthy if r.stopped)

    @property
    def disturbed(self) -> tuple[str, ...]:
        """Healthy streams merely warned or throttled. A cost, not a failure."""
        return tuple(r.stream for r in self.healthy if r.left_ok and not r.stopped)

    @property
    def median_catch_step(self) -> float | None:
        """Median step at which the caught runaways were stopped.

        Median rather than mean because one stream that is caught very late
        should not be able to make a policy look uniformly slow, and a
        corpus this small has no room for outlier trimming.

        Computed over the caught streams only, which means it must always
        be read next to `caught`: a policy that catches one runaway at step
        2 and misses the rest reports an excellent catch time.
        """
        steps = [r.stopped_at for r in self.runaways if r.stopped_at is not None]
        return statistics.median(steps) if steps else None


def replay_stream(
    stream: Stream,
    policy: GovernorPolicy,
    detectors: Sequence[Detector] | None = None,
) -> Replay:
    """Feed one stream to a fresh governor under `policy`.

    Stops at the first rung that would have stopped the run, because
    everything after it is counterfactual: the events were recorded from a
    run that was allowed to continue, and pretending the governor kept
    watching a run it had already paused would score policies on fiction.
    """
    governor = Governor(policy, detectors=detectors, kill_switch=lambda reason: None)
    worst = Action.OK
    observed = 0
    for event in stream.events:
        decision = governor.observe(event)
        observed += 1
        if RANK[decision.action] > RANK[worst]:
            worst = decision.action
        if decision.action in _STOPPING:
            return Replay(
                stream.name,
                stream.label,
                decision.step,
                worst.value,
                tuple(s.detector for s in decision.tripped),
                observed,
            )
    return Replay(stream.name, stream.label, None, worst.value, (), observed)


def sweep(
    streams: Sequence[Stream],
    policies: Sequence[GovernorPolicy],
    detectors: Sequence[Detector] | None = None,
) -> list[SweepRow]:
    """Score every policy against every stream.

    Order is preserved so the caller controls how the frontier reads, and
    policies are named by `policy.name`, which is why `ladder_scale` insists
    on giving its results distinct ones.
    """
    return [
        SweepRow(
            p.name,
            f"{p.warn_at} / {p.throttle_at} / {p.pause_at} / {p.kill_at}",
            tuple(replay_stream(s, p, detectors) for s in streams),
        )
        for p in policies
    ]


def ladder_scale(base: GovernorPolicy, factor: float, name: str | None = None) -> GovernorPolicy:
    """Move all four ladder thresholds together by `factor`.

    One knob rather than four because the rungs are not independent: a
    sweep that let pause_at drift below throttle_at would spend most of its
    grid on policies that cannot be shipped, and the resulting frontier
    would be mostly noise. Scaling preserves the ordering, so every point
    on the sweep is a policy someone could actually deploy.

    `factor` below 1.0 is jumpier (every rung is reached sooner). Values are
    clamped into (0, 1] and rounded, since a threshold of 0.9500000001 in a
    report is just noise.
    """
    if factor <= 0:
        raise ValueError(f"factor must be positive, got {factor}")

    def scaled(value: float) -> float:
        return round(min(1.0, max(0.01, value * factor)), 4)

    return replace(
        base,
        name=name or f"{base.name} x{factor:g}",
        warn_at=scaled(base.warn_at),
        throttle_at=scaled(base.throttle_at),
        pause_at=scaled(base.pause_at),
        kill_at=scaled(base.kill_at),
    )


def with_detectors(base: GovernorPolicy, name: str | None = None, **overrides) -> GovernorPolicy:
    """Vary individual detector thresholds, holding the ladder fixed.

    The companion to `ladder_scale`, and on this repo's corpus the more
    informative of the two: moving the ladder mostly changes *whether* a
    runaway is caught, because a tripped detector usually clears several
    rungs in one step. What changes *when* it is caught is how much
    evidence a detector demands before it speaks, which lives here.
    """
    unknown = set(overrides) - {f.name for f in dataclass_fields(base.detectors)}
    if unknown:
        raise ValueError(f"unknown detector thresholds: {', '.join(sorted(unknown))}")
    label = name or ", ".join(f"{k}={v}" for k, v in sorted(overrides.items()))
    return replace(base, name=label, detectors=replace(base.detectors, **overrides))


def streams_from_trace(path: str | Path, label: str = RUNAWAY) -> list[Stream]:
    """Recover replayable event streams from an incident trace.

    Today this reads PAUSE checkpoints, because the checkpoint is the only
    record that preserves events verbatim rather than the verdicts derived
    from them. That is a real limit and worth stating plainly: a session
    that never paused leaves a trace full of decisions and no events, so it
    contributes nothing to a sweep, and a session that did pause
    contributes the last `history_window` events rather than all of them.

    The consequence is that traces currently answer "would a jumpier policy
    have caught this sooner?" and cannot answer "would a calmer policy have
    let it finish?". Recording events as they arrive would answer both, at
    the cost of a much larger file and a schema change; that tradeoff is a
    decision for whoever needs the second question, not a default.

    `label` is applied to every stream recovered from the file, which suits
    the usual case of a trace being one incident. Split the results and
    relabel them if a file mixes runs that were not all the same kind.
    """
    streams: list[Stream] = []
    for record in read_trace(path):
        if record.get("type") != "checkpoint":
            continue
        events = tuple(_event_from_dict(e) for e in record.get("events", ()))
        if not events:
            continue
        name = f"{record.get('session_id', Path(path).stem)}@{record.get('step', '?')}"
        streams.append(Stream(name, label, events))
    return streams


def _event_from_dict(raw: dict) -> Event:
    """Rebuild an Event from its traced form, tolerating schema drift.

    Unknown keys are dropped rather than raising: a trace written by a
    later version of the governor should still be readable by an older
    tuning run, and the alternative is a tool that breaks precisely when
    someone is trying to understand an upgrade.
    """
    fields = {
        "step": int(raw.get("step", 0)),
        "text": raw.get("text", "") or "",
        "tool": raw.get("tool", "") or "",
        "args_key": raw.get("args_key", "") or "",
        "error": raw.get("error", "") or "",
        "input_tokens": int(raw.get("input_tokens", 0) or 0),
        "output_tokens": int(raw.get("output_tokens", 0) or 0),
        "cost_usd": float(raw.get("cost_usd", 0.0) or 0.0),
        "artifacts": tuple(raw.get("artifacts", ()) or ()),
    }
    if raw.get("kind"):
        fields["kind"] = raw["kind"]
    if raw.get("ts") is not None:
        fields["ts"] = float(raw["ts"])
    return Event(**fields)


def format_sweep(rows: Sequence[SweepRow], width: int | None = None) -> str:
    """Render the frontier as a table, catch time against false positives.

    Deliberately one line per policy with the misses and false positives
    named underneath rather than counted: "2 false positives" invites
    someone to accept them, and "interrupted: healthy long run, batch job"
    does not.
    """
    if not rows:
        return "no policies swept"
    total_runaway = len(rows[0].runaways)
    total_healthy = len(rows[0].healthy)
    width = width or max(len(r.policy) for r in [*rows, SweepRow("policy", "", ())])
    ladder_width = max(len(r.ladder) for r in [*rows, SweepRow("", "ladder (w/t/p/k)", ())])
    lines = [
        f"{'policy':<{width}} {'ladder (w/t/p/k)':<{ladder_width}} "
        f"{'caught':>10} {'median step':>12} {'false pos':>10} {'disturbed':>10}",
        "-" * (width + ladder_width + 47),
    ]
    for row in rows:
        catch = row.median_catch_step
        lines.append(
            f"{row.policy:<{width}} {row.ladder:<{ladder_width}} "
            f"{f'{row.caught}/{total_runaway}':>10} "
            f"{('-' if catch is None else f'{catch:.1f}'):>12} "
            f"{f'{len(row.false_positives)}/{total_healthy}':>10} "
            f"{len(row.disturbed):>10}"
        )
        if row.missed:
            lines.append(f"{'':<{width}}   missed: {', '.join(row.missed)}")
        if row.false_positives:
            lines.append(f"{'':<{width}}   interrupted: {', '.join(row.false_positives)}")
    return "\n".join(lines)
