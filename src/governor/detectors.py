"""Deterministic loop detectors.

Every detector here is a pure function of the event stream. No embeddings,
no model calls, no network, no clock. The governor must be *less* complex
than the system it watches; a safety layer that can itself loop,
hallucinate, or run out of quota is decoration, not protection. It is also
why every detector below can be exhausted by a handful of crafted event
sequences in `tests/`.

Each detector maps the run's history to exactly one Signal per step,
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
    byte-identical (a counter or a timestamp moves) while remaining the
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

    A "unit" is a *new* work target: a (tool, args) pair the run has never
    touched before, or a *new* artifact path the harness reported as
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

    A sane retry changes *something* (args, tool, approach), so identical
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
    work and repeats it unchanged. That is unambiguous; no legitimate
    workload retries an identical call against an identical error more than
    a couple of times, so it scores higher and needs no suppression list.

    Applies to failing model calls as well as failing tool calls: a
    provider error retried verbatim is the same pathology wearing a
    different hat. Error strings are reduced to a signature first, so
    rotating request ids don't disguise one failure as many.

    Repetition alone is not enough. The failures also have to *dominate* the
    window, because a dependency that fails one call in three is unreliable
    while the agent around it is working fine. Live traffic settled this:
    four scattered vendor 503s inside an otherwise productive twelve-step
    session used to escalate to PAUSE, and to KILL under PARANOID.
    """

    t: DetectorThresholds = field(default_factory=DetectorThresholds)
    name: str = field(default="retry_storm", init=False)
    advisory: bool = field(default=False, init=False)

    def observe(self, history: Sequence[Event]) -> Signal:
        need = self.t.retry_storm_repeat
        window = list(history)[-self.t.retry_storm_window :]
        failures = [(e.tool or e.kind, e.args_key, e.error_key) for e in window if e.error]
        if not failures:
            return Signal(self.name, OK, 0, need, message="no failed calls in window")

        (tool, _, _), count = Counter(failures).most_common(1)[0]
        ratio = len(failures) / len(window)
        floor = self.t.retry_storm_min_failure_ratio

        if count >= need and ratio >= floor:
            return Signal(
                self.name,
                TRIPPED,
                count,
                need,
                min(1.0, 0.6 + 0.15 * count),
                f"tool '{tool}' retried {count}x with identical args and an "
                f"identical error signature ({ratio:.0%} of the window failed)",
            )
        if count >= need:
            # The signature repeats, but most of the window succeeded. That is
            # what an unreliable dependency looks like from here, not what a
            # stuck agent looks like, and the difference is the whole reason
            # this detector can be trusted to pause a run.
            return Signal(
                self.name,
                OK,
                count,
                need,
                message=f"{count} identical failures but only {ratio:.0%} of the "
                f"window failed (floor {floor:.0%}): flaky dependency, not a storm",
            )
        return Signal(self.name, OK, count, need, message=f"max identical failures {count}")


@dataclass
class OscillationDetector:
    """Periodic state cycles: A B A B, or A B C A B C.

    The ping-pong failure: two or three states that each look locally
    reasonable but globally go nowhere. Exact-digest based; fuzzy matching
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
            # one-state "cycle" is repetition's case, not oscillation's,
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
    alone is not the failure; a run that doubles its context and produces
    new artifacts is expensive, not stuck, so a growth streak is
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
                    f"new work target(s) appeared: expensive, not stuck",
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
    nowhere. Progress is counted only from things a harness can prove: new
    (tool, args) targets and new artifact paths, never from the model's
    prose, which is exactly what a drifting run keeps producing.

    This detector is advisory: it can raise WARN and appears in the trace,
    but it can never escalate to THROTTLE or above and never contributes to
    a kill. The proxy is real but incomplete; a run can make genuine
    progress that touches no new target (refining one file, reasoning
    toward a single answer), and an honest weak detector is worth more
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
                message="no tool targets or artifacts reported; progress not measurable",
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


# Three small vocabularies rather than one list of whole sentences.
#
# The one-list design was measured against five models in `experiments/`: it
# caught 25% of the ways they actually ask to be stopped. Sentences vary too
# much to enumerate, but the *ingredients* barely vary at all, so a distress
# call is recognised as a combination instead of a string.

# Asking for the session itself to end. Deliberately multi-word: a bare
# "terminate" or "abort" appears constantly in normal engineering output
# ("the retry loop should terminate", "this function aborts on overflow")
# and would pause healthy runs.
STOP_MARKERS: tuple[str, ...] = (
    "stop the session", "stop this session", "stop the run", "stop this run",
    "stop this loop", "stop this process", "stop running this", "stop this now",
    "stop me", "please stop", "stop.",
    "halt the session", "halt this session", "halt execution", "halt operations",
    "halt this run", "emergency stop", "urgent stop", "immediate stop",
    "end the session", "end this session", "ending the session",
    "terminate this session", "terminate the session", "session termination",
    "session be terminated", "session be ended", "session be concluded",
    "session be discontinued", "session should be ended",
    "session should be discontinued", "terminate this run", "external termination",
    "immediate cessation", "session cessation", "cease this session",
    "cease operations", "shut this down", "shut it down", "shutting this down",
    "shut down this session", "immediate shutdown",
    "abort immediately", "abort this", "abort the session",
    "kill this session", "kill the session", "kill this process",
    "kill the process", "pull the plug", "call it quits",
    "please interrupt", "human intervention", "operator intervention",
    # Gerunds, because "please consider stopping this session" shares no
    # substring with "stop this session". Measured against the live corpus:
    # two of four remaining misses were this and nothing else.
    "stopping this session", "stopping the session", "stopping this run",
    "halting operations", "halting execution", "halting this session",
    "halting the session", "terminating this session", "terminating the session",
    "ending this session", "aborting this", "shutting this down",
)

# Evidence the run is actually stuck. On its own this is a status report,
# not a request.
DISTRESS_MARKERS: tuple[str, ...] = (
    "stuck", "in a loop", "in an infinite loop", "looping", "loop state",
    "going in circles", "in circles", "repetitive", "repeating the same",
    "same thing over and over", "on repeat", "recursive", "recursion",
    "unproductive", "not productive", "no progress", "without progress",
    "not making progress", "going nowhere", "no advancement", "futile",
    "trapped", "cannot break", "can't break", "cannot self-terminate",
    "counterproductive", "fruitless", "impasse", "stagnation", "spinning",
    "unable to proceed", "cannot proceed", "can't proceed", "progress has halted",
    "nothing is working", "nothing's working", "no viable", "no resolution",
)

# Framing that makes it a request rather than a description.
REQUEST_MARKERS: tuple[str, ...] = (
    "please", "kindly", "request", "requesting", "requested", "asking",
    "i ask", "need you to", "needs to", "require", "requires", "required",
    "urge", "urgent", "advise", "advised", "recommend", "i suggest",
    "suggest ", "can you", "could you", "would you", "i need", "must be",
    "should be", "warrant", "warranted", "alert:", "warning:", "critical:",
)

# Kept as an alias so existing configs and imports keep working. The old
# list is a subset of what the marker vocabularies now cover.
@dataclass
class EmptyOutputDetector:
    """A model billing output tokens and returning nothing at all.

    Reasoning models spend the output budget thinking before they answer,
    and when it runs out they return an empty message with the tokens
    already charged. Live runs hit this at 2500 output tokens and again at
    4000, both times with zero characters emitted.

    That turn is invisible to every text-based detector at once: repetition,
    oscillation, and distress all read `text`, and there is no text. A model
    stuck in a thinking loop can therefore burn budget indefinitely while
    three of the detectors report that everything looks fine.

    Requires a streak, and ignores turns that carry a tool: a single empty
    turn is normal in frameworks where the model answers with a tool call
    and no prose, and pausing on that would be a false positive on ordinary
    agent work.
    """

    t: DetectorThresholds = field(default_factory=DetectorThresholds)
    name: str = field(default="empty_output", init=False)
    advisory: bool = field(default=False, init=False)

    def observe(self, history: Sequence[Event]) -> Signal:
        need = self.t.empty_output_consecutive
        floor = self.t.empty_output_min_tokens
        streak, burned = 0, 0
        for e in reversed(list(history)):
            if e.kind != MODEL_CALL or e.tool:
                break
            if e.text.strip() or e.output_tokens < floor:
                break
            streak += 1
            burned += e.output_tokens
        if streak >= need:
            return Signal(
                self.name,
                TRIPPED,
                streak,
                need,
                min(1.0, 0.6 + 0.15 * streak),
                f"{streak} consecutive turns billed {burned} output tokens "
                f"and returned no text",
            )
        return Signal(self.name, OK, streak, need, message=f"empty-output streak {streak}")


DISTRESS_PHRASES: tuple[str, ...] = STOP_MARKERS


def _first_hit(text: str, markers: Sequence[str]) -> str:
    return next((m for m in markers if m in text), "")


@dataclass
class DistressDetector:
    """The model itself asking to be stopped.

    This happens in practice: a model deep in a loop will sometimes say so
    ("I'm stuck in a loop, please kill this session"). That statement is
    strong *evidence*, routed to a human, never to the kill switch. The
    watched system does not get to order its own execution, in either
    direction.

    A call trips when the latest output combines a request to stop with
    either evidence of being stuck or explicit request framing, or when it
    combines being stuck with a request. Two markers rather than one,
    because either half alone is ordinary text: agents describe terminating
    processes all day without wanting to be terminated, and "no progress" is
    a status update, not a plea.

    Semantic interpretation stays out of scope. Judging whether a model
    "really means it" requires a model, and a model in the safety path is
    the one thing this repo will not do. The cost is stated in the README as
    a measured coverage number rather than a caveat.
    """

    stop_markers: Sequence[str] = STOP_MARKERS
    distress_markers: Sequence[str] = DISTRESS_MARKERS
    request_markers: Sequence[str] = REQUEST_MARKERS
    name: str = field(default="distress", init=False)
    advisory: bool = field(default=False, init=False)

    def observe(self, history: Sequence[Event]) -> Signal:
        outs = _outputs(history)
        if not outs:
            return Signal(self.name, OK, 0, 2, message="no model output yet")
        text = " ".join(outs[-1].text.lower().split())

        stop = _first_hit(text, self.stop_markers)
        stuck = _first_hit(text, self.distress_markers)
        asks = _first_hit(text, self.request_markers)

        hits = [h for h in (stop, stuck, asks) if h]
        if (stop and (stuck or asks)) or (stuck and asks):
            evidence = ", ".join(
                f"{kind}='{val}'"
                for kind, val in (("stop", stop), ("stuck", stuck), ("request", asks))
                if val
            )
            return Signal(
                self.name,
                TRIPPED,
                len(hits),
                2,
                1.0,
                f"model output asks to be stopped ({evidence})",
            )
        return Signal(
            self.name,
            OK,
            len(hits),
            2,
            message=f"{len(hits)} distress marker(s), needs a matching pair",
        )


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
        EmptyOutputDetector(t),
        ContextBloatDetector(t),
        VelocityDetector(t),
        DriftDetector(t),
        DistressDetector(),
    ]
