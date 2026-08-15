"""Deterministic loop detectors.

Every detector is deliberately dumb: no embeddings, no model calls, no
network. The watchdog must be *less* complex than the system it watches —
a safety layer that can itself loop, hallucinate, or run out of quota is
decoration, not protection.

Each detector maps the run's event history to at most one Signal per step
(severity 0.0–1.0 plus a human-readable message). Detectors never act;
they only testify. The watchdog decides.
"""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Protocol, Sequence, runtime_checkable

from .events import MODEL_CALL, TOOL_CALL, Event


@dataclass(frozen=True)
class Signal:
    detector: str
    severity: float  # 0.0 - 1.0
    message: str


@runtime_checkable
class Detector(Protocol):
    name: str

    def observe(self, history: Sequence[Event]) -> Signal | None: ...


# -- fingerprints -----------------------------------------------------------


_DIGITS = re.compile(r"\d+")


def _normalize(text: str) -> str:
    """Lowercase, collapse whitespace, and mask digit runs.

    Counters, attempt numbers, IDs, and timestamps are the classic
    loop-disguise: the text changes on every turn while meaning nothing
    new. Masking digits lets both repetition and cycle detection see
    through it.
    """
    return _DIGITS.sub("#", " ".join(text.lower().split()))


def _shingles(text: str, n: int = 5) -> frozenset[int]:
    """Word-shingle fingerprint for near-duplicate detection.

    Shingles (not whole-text hashes) because runaway loops are rarely
    byte-identical — a counter or timestamp changes — while remaining
    semantically identical.
    """
    words = _normalize(text).split()
    if not words:
        return frozenset()
    if len(words) <= n:
        return frozenset([hash(" ".join(words))])
    return frozenset(hash(" ".join(words[i : i + n])) for i in range(len(words) - n + 1))


def _jaccard(a: frozenset[int], b: frozenset[int]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _digest(event: Event) -> str:
    """Exact-match digest for cycle detection (oscillation)."""
    blob = f"{event.kind}|{event.tool}|{event.args_key}|{_normalize(event.text)}"
    return hashlib.blake2b(blob.encode(), digest_size=8).hexdigest()


def _outputs(history: Sequence[Event]) -> list[Event]:
    return [e for e in history if e.kind == MODEL_CALL and e.text]


# -- detectors ---------------------------------------------------------------


@dataclass
class RepetitionDetector:
    """Near-duplicate model outputs, back to back.

    The canonical runaway: the model emits (almost) the same text every
    turn. Tolerates counters/timestamps via shingle similarity; requires a
    *streak* so a single repeated answer ("yes", "done") doesn't trip it.
    """

    similarity: float = 0.85
    consecutive: int = 3
    name: str = field(default="repetition", init=False)

    def observe(self, history: Sequence[Event]) -> Signal | None:
        outs = _outputs(history)
        if len(outs) < self.consecutive + 1:
            return None
        fps = [_shingles(o.text) for o in outs]
        streak = 0
        for i in range(len(fps) - 1, 0, -1):
            if _jaccard(fps[i], fps[i - 1]) >= self.similarity:
                streak += 1
            else:
                break
        if streak >= self.consecutive:
            severity = min(1.0, 0.5 + 0.15 * streak)
            return Signal(
                self.name,
                severity,
                f"{streak + 1} consecutive near-duplicate outputs "
                f"(jaccard >= {self.similarity})",
            )
        return None


@dataclass
class ToolLoopDetector:
    """The same tool called with the same arguments, over and over.

    Retry storms and 'the API lied to me, let me ask again' loops. A sane
    retry changes *something* — args, tool, approach — so identical calls
    are pathology, not persistence.
    """

    repeat: int = 3
    window: int = 12
    name: str = field(default="tool_loop", init=False)

    def observe(self, history: Sequence[Event]) -> Signal | None:
        calls = [(e.tool, e.args_key) for e in history if e.kind == TOOL_CALL][-self.window :]
        if not calls:
            return None
        (tool, _), count = Counter(calls).most_common(1)[0]
        if count >= self.repeat:
            severity = min(1.0, 0.5 + 0.15 * count)
            return Signal(
                self.name,
                severity,
                f"tool '{tool}' called {count}x with identical args "
                f"in the last {len(calls)} tool calls",
            )
        return None


@dataclass
class OscillationDetector:
    """Periodic state cycles: A B A B, or A B C A B C.

    The ping-pong failure: two (or three) states that each look locally
    reasonable but globally go nowhere. Exact-digest based — fuzzy matching
    belongs to RepetitionDetector; cycle detection needs precision to keep
    false positives off legitimately periodic work (which is rare and
    usually short).
    """

    max_period: int = 3
    min_cycles: int = 2
    name: str = field(default="oscillation", init=False)

    def observe(self, history: Sequence[Event]) -> Signal | None:
        seq = [_digest(e) for e in history if e.kind in (MODEL_CALL, TOOL_CALL)]
        for period in range(2, self.max_period + 1):
            if len(seq) < period * self.min_cycles:
                continue
            pattern = seq[-period:]
            # A constant tail matches every period mathematically, but a
            # one-state 'cycle' is repetition's case, not oscillation's —
            # require the pattern to actually alternate between states.
            if len(set(pattern)) < 2:
                continue
            cycles = 0
            i = len(seq)
            while i - period >= 0 and seq[i - period : i] == pattern:
                cycles += 1
                i -= period
            if cycles >= self.min_cycles:
                severity = min(1.0, 0.5 + 0.2 * cycles)
                return Signal(
                    self.name,
                    severity,
                    f"state cycle of period {period} repeated {cycles}x",
                )
        return None


@dataclass
class ContextBloatDetector:
    """Prompt size growing geometrically, turn over turn.

    The quiet budget-killer: each turn resends the whole transcript plus
    more, so cost grows quadratically while progress stays flat. Healthy
    conversations grow roughly linearly; >= ~2x per turn, sustained, is a
    spiral.
    """

    growth: float = 1.8
    consecutive: int = 3
    min_tokens: int = 200  # ignore tiny contexts doubling from 10 -> 20
    name: str = field(default="context_bloat", init=False)

    def observe(self, history: Sequence[Event]) -> Signal | None:
        sizes = [e.input_tokens for e in history if e.kind == MODEL_CALL and e.input_tokens > 0]
        streak = 0
        for i in range(len(sizes) - 1, 0, -1):
            prev, cur = sizes[i - 1], sizes[i]
            if prev >= self.min_tokens and cur >= self.growth * prev:
                streak += 1
            else:
                break
        if streak >= self.consecutive:
            severity = min(1.0, 0.6 + 0.1 * streak)
            return Signal(
                self.name,
                severity,
                f"prompt size grew >= {self.growth}x for {streak} consecutive calls "
                f"(now {sizes[-1]} tokens)",
            )
        return None


@dataclass
class VelocityDetector:
    """Token burn rate over a sliding window.

    Catches loops that stay 'novel' enough to dodge repetition detection
    but are burning budget at a rate no healthy task needs. This is a
    *rate* limit, not a total limit: healthy long runs pass, fast loops
    trip.
    """

    window: int = 5
    max_tokens_in_window: int = 20_000
    name: str = field(default="velocity", init=False)

    def observe(self, history: Sequence[Event]) -> Signal | None:
        calls = [e for e in history if e.kind == MODEL_CALL][-self.window :]
        if len(calls) < self.window:
            return None
        total = sum(e.total_tokens for e in calls)
        if total > self.max_tokens_in_window:
            ratio = total / self.max_tokens_in_window
            severity = min(1.0, 0.5 * ratio)
            return Signal(
                self.name,
                severity,
                f"{total} tokens in last {len(calls)} calls "
                f"(budget {self.max_tokens_in_window})",
            )
        return None


@dataclass
class StallDetector:
    """Outputs stay technically novel but add no new information.

    The 'thesaurus loop': wording drifts just enough to stay under the
    repetition threshold while saying nothing new. Novelty is measured
    against the whole recent window, not just the previous turn. Weakest
    detector by weight — it warns, it doesn't condemn.
    """

    patience: int = 6
    novelty_floor: float = 0.15
    window: int = 12
    name: str = field(default="stall", init=False)

    def observe(self, history: Sequence[Event]) -> Signal | None:
        outs = _outputs(history)[-self.window :]
        if len(outs) <= self.patience:
            return None
        fps = [_shingles(o.text) for o in outs]
        start = len(fps) - self.patience
        stalled = 0
        for idx in range(start, len(fps)):
            best = max((_jaccard(fps[idx], fps[j]) for j in range(idx)), default=0.0)
            if 1.0 - best < self.novelty_floor:
                stalled += 1
        if stalled >= self.patience:
            return Signal(
                self.name,
                0.7,
                f"no materially new output content for {stalled} consecutive steps",
            )
        return None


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

    This happens in practice: a model deep in a loop will sometimes say
    so ('I'm stuck in a loop, please kill this session'). That statement
    is strong *evidence* — but it is routed to a human by default, never
    treated as authority: the watched system doesn't get to order its own
    execution, and it doesn't get to cry wolf into an automatic kill.
    """

    phrases: Sequence[str] = DISTRESS_PHRASES
    name: str = field(default="distress", init=False)

    def observe(self, history: Sequence[Event]) -> Signal | None:
        outs = _outputs(history)
        if not outs:
            return None
        text = outs[-1].text.lower()
        for phrase in self.phrases:
            if phrase in text:
                return Signal(
                    self.name,
                    1.0,
                    f"model output contains distress phrase: '{phrase}'",
                )
        return None


def default_detectors() -> list[Detector]:
    return [
        RepetitionDetector(),
        ToolLoopDetector(),
        OscillationDetector(),
        ContextBloatDetector(),
        VelocityDetector(),
        StallDetector(),
        DistressDetector(),
    ]
