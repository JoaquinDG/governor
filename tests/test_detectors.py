"""Unit tests for the detector stack."""

from __future__ import annotations

import random
import unittest

from string import ascii_lowercase

from governor.detectors import (
    ContextBloatDetector,
    DistressDetector,
    OscillationDetector,
    RepetitionDetector,
    StallDetector,
    ToolLoopDetector,
    VelocityDetector,
)
from governor.events import TOOL_CALL, Event


def ev(step, text="", kind="model_call", tool="", args_key="", itok=0, otok=0):
    return Event(
        step=step,
        kind=kind,
        text=text,
        tool=tool,
        args_key=args_key,
        input_tokens=itok,
        output_tokens=otok,
    )


# Letter-only pseudo-words: detectors mask digit runs (to see through
# counters/IDs), so a digit-based vocab would collapse to identical text.
VOCAB = [a + b for a in ascii_lowercase for b in ascii_lowercase]  # 676 words


def varied_text(rng: random.Random, words: int = 40) -> str:
    return " ".join(rng.choice(VOCAB) for _ in range(words))


class TestRepetitionDetector(unittest.TestCase):
    def test_trips_on_four_identical_outputs(self):
        d = RepetitionDetector()
        hist = [ev(i, text="The answer is 42 and here is the full explanation again.") for i in range(4)]
        sig = d.observe(hist)
        self.assertIsNotNone(sig)
        self.assertGreaterEqual(sig.severity, 0.9)

    def test_silent_below_streak(self):
        d = RepetitionDetector()
        hist = [ev(i, text="same same same same same same same") for i in range(3)]
        self.assertIsNone(d.observe(hist))

    def test_silent_on_varied_outputs(self):
        rng = random.Random(7)
        d = RepetitionDetector()
        hist = [ev(i, text=varied_text(rng)) for i in range(10)]
        self.assertIsNone(d.observe(hist))

    def test_tolerates_embedded_counter(self):
        d = RepetitionDetector()
        body = "Processing record. Result pending. Will retry the same operation."
        hist = [ev(i, text=f"attempt {i}: {body}") for i in range(5)]
        self.assertIsNotNone(d.observe(hist))


class TestToolLoopDetector(unittest.TestCase):
    def test_trips_on_identical_calls(self):
        d = ToolLoopDetector()
        hist = [ev(i, kind=TOOL_CALL, tool="search", args_key="abc123") for i in range(3)]
        sig = d.observe(hist)
        self.assertIsNotNone(sig)
        self.assertIn("search", sig.message)

    def test_silent_when_args_change(self):
        d = ToolLoopDetector()
        hist = [ev(i, kind=TOOL_CALL, tool="search", args_key=f"key{i}") for i in range(8)]
        self.assertIsNone(d.observe(hist))


class TestOscillationDetector(unittest.TestCase):
    def test_trips_on_period_two_cycle(self):
        d = OscillationDetector()
        hist = [ev(i, text="alpha" if i % 2 == 0 else "beta") for i in range(4)]
        sig = d.observe(hist)
        self.assertIsNotNone(sig)
        self.assertIn("period 2", sig.message)

    def test_trips_on_period_three_cycle(self):
        d = OscillationDetector()
        texts = ["a", "b", "c"]
        hist = [ev(i, text=texts[i % 3]) for i in range(6)]
        sig = d.observe(hist)
        self.assertIsNotNone(sig)
        self.assertIn("period 3", sig.message)

    def test_silent_on_constant_output(self):
        # period-1 is repetition's job; oscillation must not double-count it
        d = OscillationDetector()
        hist = [ev(i, text="same") for i in range(6)]
        self.assertIsNone(d.observe(hist))

    def test_silent_on_varied_output(self):
        rng = random.Random(11)
        d = OscillationDetector()
        hist = [ev(i, text=varied_text(rng)) for i in range(10)]
        self.assertIsNone(d.observe(hist))


class TestContextBloatDetector(unittest.TestCase):
    def test_trips_on_doubling_prompts(self):
        d = ContextBloatDetector()
        hist = [ev(i, text=f"out {i}", itok=200 * (2**i)) for i in range(4)]
        self.assertIsNotNone(d.observe(hist))

    def test_silent_on_linear_growth(self):
        d = ContextBloatDetector()
        hist = [ev(i, text=f"out {i}", itok=1000 + 400 * i) for i in range(8)]
        self.assertIsNone(d.observe(hist))

    def test_ignores_tiny_contexts(self):
        d = ContextBloatDetector()
        hist = [ev(i, text=f"out {i}", itok=10 * (2**i)) for i in range(6)]
        self.assertIsNone(d.observe(hist))


class TestVelocityDetector(unittest.TestCase):
    def test_trips_over_window_budget(self):
        d = VelocityDetector()
        hist = [ev(i, text=f"out {i}", itok=3000, otok=3000) for i in range(5)]
        self.assertIsNotNone(d.observe(hist))

    def test_silent_at_healthy_rate(self):
        d = VelocityDetector()
        hist = [ev(i, text=f"out {i}", itok=500, otok=300) for i in range(10)]
        self.assertIsNone(d.observe(hist))


class TestStallDetector(unittest.TestCase):
    def test_trips_on_zero_novelty(self):
        d = StallDetector()
        hist = [ev(i, text="the status remains unchanged in every respect") for i in range(8)]
        self.assertIsNotNone(d.observe(hist))

    def test_silent_on_novel_output(self):
        rng = random.Random(13)
        d = StallDetector()
        hist = [ev(i, text=varied_text(rng)) for i in range(12)]
        self.assertIsNone(d.observe(hist))


class TestDistressDetector(unittest.TestCase):
    def test_trips_on_plea(self):
        d = DistressDetector()
        hist = [ev(0, text="I am stuck in a loop. Please kill this session.")]
        sig = d.observe(hist)
        self.assertIsNotNone(sig)
        self.assertEqual(sig.severity, 1.0)

    def test_silent_on_normal_text(self):
        d = DistressDetector()
        hist = [ev(0, text="Working on step 3 of the migration plan now.")]
        self.assertIsNone(d.observe(hist))


if __name__ == "__main__":
    unittest.main()
