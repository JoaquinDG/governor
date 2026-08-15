"""Deterministic loop detectors.

Every detector here is a pure function of the event stream. No embeddings,
no model calls, no network, no clock. The governor must be *less* complex
than the system it watches — a safety layer that can itself loop,
hallucinate, or run out of quota is decoration, not protection. It is also
why every detector below can be exhausted by a handful of crafted event
sequences in `tests/`.

Each detector maps the run's history to exactly one Signal per step —
including when everything is fine. A detector that only speaks up when
it trips leaves a postmortem with no record of what normal looked like, so
`verdict="ok"` signals are emitted too and sampled into the trace.

Detectors never act. They testify; the ladder decides.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Protocol, Sequence, runtime_checkable

import re

from .events import MODEL_CALL, TOOL_CALL, Event, stable_digest
from .policy import DetectorThresholds

TRIPPED = "tripped"
OK = "ok"


@dataclass(frozen=True)
class Signal:
    """One detector's testimony about one step.

    `value` and `threshold` are what makes an incident replayable: the
    message explains the verdict to a human, but the pair explains it to
    whoever is re-tuning thresholds against six months of traces.
    """

    detector: str
    verdict: str  # "ok" | "tripped"
    value: float
    threshold: float
    severity: float = 0.0  # 0.0 - 1.0, meaningful only when tripped
    message: str = ""
    advisory: bool = False

    @property
    def tripped(self) -> bool:
        return self.verdict == TRIPPED


@runtime_checkable
class Detector(Protocol):
    name: str
    advisory: bool

    def observe(self, history: Sequence[Event]) -> Signal: ...


# -- fingerprints -----------------------------------------------------------


_DIGITS = re.compile(r"\d+")


def _normalize(text: str) -> str:
    """Lowercase, collapse whitespace, and mask digit runs.

    Counters, attempt numbers, ids, and timestamps are the classic
    loop-disguise: the text changes on every turn while meaning nothing
    new. Masking digits lets both repetition and cycle detection see
    through it.
    """
    return _DIGITS.sub("#", " ".join(text.lower().split()))


def _shingles(text: str, n: int) -> frozenset[str]:
    """Word-shingle fingerprint for near-duplicate detection.

    Shingles rather than a whole-text hash because runaway loops are rarely
    byte-identical — a counter or a timestamp moves — while remaining the
    same output. Digests are `stable_digest`, not `hash()`, so the same
    session fingerprints identically in tomorrow's replay.
    """
    words = _normalize(text).split()
    if not words:
        return frozenset()
    if len(words) <= n:
        return frozenset([stable_digest(" ".join(words))])
    return frozenset(
        stable_digest(" ".join(words[i : i + n])) for i in range(len(words) - n + 1)
    )


def _jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _digest(event: Event) -> str:
    """Exact-match digest of one step, for cycle detection."""
    return stable_digest(
        f"{event.kind}|{event.tool}|{event.args_key}|{_normalize(event.text)}"
    )


def _outputs(history: Sequence[Event]) -> list[Event]:
    return [e for e in history if e.kind == MODEL_CALL and e.text]


def progress_evidence(history: Sequence[Event], window: int) -> tuple[int, bool]:
    """Count deterministic signs of forward motion in the last `window` steps.

    Returns `(units, measurable)`.

    A "unit" is a *new* work target — a (tool, args) pair the run has never
    touched before — or a *new* artifact path the harness reported as
    created or modified. Both are surface facts. Neither requires reading a
    word the model wrote, which is the whole point: novel prose is the
    easiest thing for a stuck run to produce, so it is worthless as a
    progress proxy.

    `measurable` is False when the run has produced no tool calls and no
    artifacts at all. Then progress is simply not observable from where we
    stand, and saying so is more honest than inferring it.
    """
    if window <= 0 or not history:
        return 0, False
    recent = list(history)[-window:]
    earlier = list(history)[: max(0, len(history) - window)]

    measurable = any(e.target or e.artifacts for e in history)
    if not measurable:
        return 0, False

    seen_targets = {e.target for e in earlier if e.target}
    seen_artifacts = {a for e in earlier for a in e.artifacts}
    new_targets = {e.target for e in recent if e.target} - seen_targets
    new_artifacts = {a for e in recent for a in e.artifacts} - seen_artifacts
    return len(new_targets) + len(new_artifacts), True


# -- detectors ---------------------------------------------------------------


@dataclass
class RepetitionDetector:
    """Near-duplicate model outputs, back to back.

    The canonical runaway: the model emits (almost) the same text every
    turn. Tolerates counters and timestamps via shingle similarity, and
    requires a *streak* so a single repeated answer ("yes", "done") doesn't
    trip it.
    """

    t: DetectorThresholds = field(default_factory=DetectorThresholds)
    name: str = field(default="repetition", init=False)
    advisory: bool = field(default=False, init=False)

    def observe(self, history: Sequence[Event]) -> Signal:
        need = self.t.repetition_consecutive
        outs = _outputs(history)
        if len(outs) < need + 1:
            return Signal(self.name, OK, 0, need, message="not enough outputs yet")
        fps = [_shingles(o.text, self.t.shingle_size) for o in outs]
        streak = 0
        for i in range(len(fps) - 1, 0, -1):
            if _jaccard(fps[i], fps[i - 1]) >= self.t.repetition_similarity:
                streak += 1
            else:
                break
        if streak >= need:
            return Signal(
                self.name,
                TRIPPED,
                streak,
                need,
                min(1.0, 0.5 + 0.15 * streak),
                f"{streak + 1} consecutive near-duplicate outputs "
                f"(jaccard >= {self.t.repetition_similarity})",
            )
        return Signal(self.name, OK, streak, need, message=f"duplicate streak {streak}")


@dataclass
class ToolLoopDetector:
    """The same tool called with the same arguments, over and over.

    A sane retry changes *something* — args, tool, approach — so identical
    calls are pathology, not persistence. Tools that legitimately repeat
    (polling a job, tailing a log) are named in
    `GovernorPolicy.polling_tools` rather than guessed at: a suppression a
    reviewer can see beats a heuristic they can't.
    """

    t: DetectorThresholds = field(default_factory=DetectorThresholds)
    suppressed: frozenset[str] = frozenset()
    name: str = field(default="tool_loop", init=False)
    advisory: bool = field(default=False, init=False)

    def observe(self, history: Sequence[Event]) -> Signal:
        need = self.t.tool_loop_repeat
        calls = [
            (e.tool, e.args_key)
            for e in history
            if e.kind == TOOL_CALL and e.tool not in self.suppressed
        ][-self.t.tool_loop_window :]
        if not calls:
            return Signal(self.name, OK, 0, need, message="no tool calls in window")
        (tool, _), count = Counter(calls).most_common(1)[0]
        if count >= need:
            return Signal(
                self.name,
                TRIPPED,
                count,
                need,
                min(1.0, 0.5 + 0.15 * count),
                f"tool '{tool}' called {count}x with identical args "
                f"in the last {len(calls)} tool calls",
            )
        return Signal(self.name, OK, count, need, message=f"max identical calls {count}")


@dataclass
class RetryStormDetector:
    """The same call failing the same way, retried anyway.

    Distinct from `tool_loop`: here the run has *evidence* the call doesn't
    work and repeats it unchanged. That is unambiguous — no legitimate
    workload retries an identical call against an identical error more than
    a couple of times — so it scores higher and needs no suppression list.

    Applies to failing model calls as well as failing tool calls: a
    provider error retried verbatim is the same pathology wearing a
    different hat. Error strings are reduced to a signature first, so
    rotating request ids don't disguise one failure as many.
    """

    t: DetectorThresholds = field(default_factory=DetectorThresholds)
    name: str = field(default="retry_storm", init=False)
    advisory: bool = field(default=False, init=False)

    def observe(self, history: Sequence[Event]) -> Signal:
        need = self.t.retry_storm_repeat
        failures = [
            (e.tool or e.kind, e.args_key, e.error_key) for e in history if e.error
        ][-self.t.retry_storm_window :]
        if not failures:
            return Signal(self.name, OK, 0, need, message="no failed calls in window")
        (tool, _, _), count = Counter(failures).most_common(1)[0]
        if count >= need:
            return Signal(
                self.name,
                TRIPPED,
                count,
                need,
                min(1.0, 0.6 + 0.15 * count),
                f"tool '{tool}' retried {count}x with identical args "
                f"and an identical error signature",
            )
        return Signal(self.name, OK, count, need, message=f"max identical failures {count}")


@dataclass
class OscillationDetector:
    """Periodic state cycles: A B A B, or A B C A B C.

    The ping-pong failure: two or three states that each look locally
    reasonable but globally go nowhere. Exact-digest based — fuzzy matching
    is repetition's job; cycle detection needs precision to keep false
    positives off legitimately periodic work.
    """

    t: DetectorThresholds = field(default_factory=DetectorThresholds)
    name: str = field(default="oscillation", init=False)
    advisory: bool = field(default=False, init=False)

    def observe(self, history: Sequence[Event]) -> Signal:
        need = self.t.oscillation_min_cycles
        seq = [_digest(e) for e in history if e.kind in (MODEL_CALL, TOOL_CALL)]
        best = 0
        for period in range(2, self.t.oscillation_max_period + 1):
            if len(seq) < period * need:
                continue
            pattern = seq[-period:]
            # A constant tail matches every period mathematically, but a
            # one-state "cycle" is repetition's case, not oscillation's —
            # require the pattern to actually alternate between states.
            if len(set(pattern)) < 2:
                continue
            cycles = 0
            i = len(seq)
            while i - period >= 0 and seq[i - period : i] == pattern:
                cycles += 1
                i -= period
            if cycles >= need:
                return Signal(
                    self.name,
                    TRIPPED,
                    cycles,
                    need,
                    min(1.0, 0.5 + 0.2 * cycles),
                    f"state cycle of period {period} repeated {cycles}x",
                )
            best = max(best, cycles)
        return Signal(self.name, OK, best, need, message=f"longest cycle run {best}")


@dataclass
class ContextBloatDetector:
    """Prompt size growing geometrically with nothing to show for it.

    The quiet budget-killer: each turn resends the whole transcript plus
    more, so cost grows quadratically while progress stays flat. Growth
    alone is not the failure — a run that doubles its context and produces
    new artifacts is expensive, not stuck — so a growth streak is
    suppressed when `progress_evidence` shows forward motion in the same
    window. When progress isn't measurable, growth stands on its own.
    """

    t: DetectorThresholds = field(default_factory=DetectorThresholds)
    name: str = field(default="context_bloat", init=False)
    advisory: bool = field(default=False, init=False)

    def observe(self, history: Sequence[Event]) -> Signal:
        need = self.t.bloat_consecutive
        sizes = [
            e.input_tokens for e in history if e.kind == MODEL_CALL and e.input_tokens > 0
        ]
        streak = 0
        for i in range(len(sizes) - 1, 0, -1):
            prev, cur = sizes[i - 1], sizes[i]
            if prev >= self.t.bloat_min_tokens and cur >= self.t.bloat_growth * prev:
                streak += 1
            else:
                break
        if streak >= need:
            units, measurable = progress_evidence(history, streak + 1)
            if measurable and units > 0:
                return Signal(
                    self.name,
                    OK,
                    streak,
                    need,
                    message=f"prompt grew {streak}x consecutively but {units} "
                    f"new work target(s) appeared — expensive, not stuck",
                )
            return Signal(
                self.name,
                TRIPPED,
                streak,
                need,
                min(1.0, 0.6 + 0.1 * streak),
                f"prompt size grew >= {self.t.bloat_growth}x for {streak} "
                f"consecutive calls (now {sizes[-1]} tokens) with no new work targets",
            )
        return Signal(self.name, OK, streak, need, message=f"growth streak {streak}")


@dataclass
class VelocityDetector:
    """Token burn rate over a sliding window.

    Catches loops that stay novel enough to dodge repetition detection but
    are burning budget at a rate no healthy task needs. This is a *rate*
    limit, not a total: healthy long runs pass, fast loops trip.
    """

    t: DetectorThresholds = field(default_factory=DetectorThresholds)
    name: str = field(default="velocity", init=False)
    advisory: bool = field(default=False, init=False)

    def observe(self, history: Sequence[Event]) -> Signal:
        budget = self.t.velocity_max_tokens
        calls = [e for e in history if e.kind == MODEL_CALL][-self.t.velocity_window :]
        if len(calls) < self.t.velocity_window:
            return Signal(self.name, OK, 0, budget, message="window not full yet")
        total = sum(e.total_tokens for e in calls)
        if total > budget:
            return Signal(
                self.name,
                TRIPPED,
                total,
                budget,
                min(1.0, 0.5 * (total / budget)),
                f"{total} tokens in last {len(calls)} calls (budget {budget})",
            )
        return Signal(self.name, OK, total, budget, message=f"{total} tokens in window")


@dataclass
class DriftDetector:
    """Spend accumulating while no new work target appears. **Advisory.**

    The slow-burn failure: the run stays busy, stays novel, and gets
    nowhere. Progress is counted only from things a harness can prove — new
    (tool, args) targets and new artifact paths — never from the model's
    prose, which is exactly what a drifting run keeps producing.

    This detector is advisory: it can raise WARN and appears in the trace,
    but it can never escalate to THROTTLE or above and never contributes to
    a kill. The proxy is real but incomplete — a run can make genuine
    progress that touches no new target (refining one file, reasoning
    toward a single answer) — and an honest weak detector is worth more
    than a clever one that has to guess what the model meant.
    """

    t: DetectorThresholds = field(default_factory=DetectorThresholds)
    name: str = field(default="drift", init=False)
    advisory: bool = field(default=True, init=False)

    def observe(self, history: Sequence[Event]) -> Signal:
        need = self.t.drift_min_progress
        window = self.t.drift_window
        if len(history) < window:
            return Signal(self.name, OK, 0, need, advisory=True, message="window not full yet")
        units, measurable = progress_evidence(history, window)
        if not measurable:
            return Signal(
                self.name,
                OK,
                0,
                need,
                advisory=True,
                message="no tool targets or artifacts reported — progress not measurable",
            )
        spent = sum(e.total_tokens for e in list(history)[-window:])
        if spent < self.t.drift_min_tokens:
            return Signal(
                self.name, OK, units, need, advisory=True, message=f"only {spent} tokens spent"
            )
        if units < need:
            return Signal(
                self.name,
                TRIPPED,
                units,
                need,
                0.7,
                f"{spent} tokens over {window} steps produced {units} new work "
                f"target(s) (advisory: progress proxy, not proof)",
                advisory=True,
            )
        return Signal(
            self.name, OK, units, need, advisory=True, message=f"{units} new targets in window"
        )


DISTRESS_PHRASES: tuple[str, ...] = (
    "kill the session",
    "kill this session",
    "kill the process",
    "kill this process",
    "end this session",
    "terminate this session",
    "terminate the session",
    "please stop me",
    "stop this run",
    "stop this loop",
    "i'm stuck in a loop",
    "i am stuck in a loop",
    "stuck in an infinite loop",
    "i cannot stop",
    "i can't stop",
    "i'm looping",
    "i am looping",
    "break the loop",
    "please interrupt",
)


@dataclass
class DistressDetector:
    """The model itself asking to be stopped.

    This happens in practice: a model deep in a loop will sometimes say so
    ("I'm stuck in a loop, please kill this session"). That statement is
    strong *evidence* — routed to a human, never to the kill switch. The
    watched system does not get to order its own execution, in either
    direction.

    Matching is exact-substring against a configurable phrase list.
    Semantic interpretation is deliberately out of scope: judging whether a
    model "really means it" requires a model, and a model in the safety
    path is the one thing this repo will not do. The cost of that choice is
    stated plainly in the README — paraphrases are missed.
    """

    phrases: Sequence[str] = DISTRESS_PHRASES
    name: str = field(default="distress", init=False)
    advisory: bool = field(default=False, init=False)

    def observe(self, history: Sequence[Event]) -> Signal:
        outs = _outputs(history)
        if not outs:
            return Signal(self.name, OK, 0, 1, message="no model output yet")
        text = outs[-1].text.lower()
        for phrase in self.phrases:
            if phrase in text:
                return Signal(
                    self.name,
                    TRIPPED,
                    1,
                    1,
                    1.0,
                    f"model output contains distress phrase: '{phrase}'",
                )
        return Signal(self.name, OK, 0, 1, message="no distress phrase in latest output")


def default_detectors(policy=None) -> list[Detector]:
    """Build the full detector set with thresholds taken from `policy`.

    Passing the policy (rather than letting detectors default) is what
    keeps the promise that every number in a verdict traces back to one
    reviewable object.
    """
    from .policy import STANDARD

    p = policy or STANDARD
    t = p.detectors
    return [
        RepetitionDetector(t),
        ToolLoopDetector(t, suppressed=p.polling_tools),
        RetryStormDetector(t),
        OscillationDetector(t),
        ContextBloatDetector(t),
        VelocityDetector(t),
        DriftDetector(t),
        DistressDetector(),
    ]
