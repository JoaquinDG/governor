"""Detector unit tests: crafted event sequences, one expectation each.

Every detector is a pure function over an event stream, which is what makes
this file possible — each case builds the exact history that should (or
should not) trip one detector, with no governor, no policy, and no state.
If a detector ever needs more setup than this, it has grown past the
complexity budget the README commits to.
"""

from __future__ import annotations

import unittest

from governor import (
    MODEL_CALL,
    TOOL_CALL,
    ContextBloatDetector,
    DistressDetector,
    DriftDetector,
    Event,
    OscillationDetector,
    RepetitionDetector,
    RetryStormDetector,
    ToolLoopDetector,
    VelocityDetector,
    canonical_args_key,
    error_signature,
    progress_evidence,
    stable_digest,
)


def out(step: int, text: str, tokens: int = 100, **kw) -> Event:
    return Event(step=step, kind=MODEL_CALL, text=text, input_tokens=tokens, **kw)


def call(step: int, tool: str, args: dict | None = None, **kw) -> Event:
    return Event(step=step, kind=TOOL_CALL, tool=tool, args_key=canonical_args_key(args), **kw)


class TestFingerprints(unittest.TestCase):
    def test_digest_is_stable_across_processes(self):
        # The whole audit story depends on this: a verdict that can't be
        # reproduced tomorrow can't be reviewed. `hash()` would fail here
        # only intermittently, which is worse than failing always.
        self.assertEqual(stable_digest("abc"), stable_digest("abc"))
        self.assertEqual(len(stable_digest("abc")), 16)

    def test_error_signature_masks_volatile_ids(self):
        a = error_signature("429 rate limited (request 4f2a91bc) after 3s")
        b = error_signature("429 rate limited (request 91ac22de) after 7s")
        self.assertEqual(a, b)

    def test_error_signature_separates_real_differences(self):
        self.assertNotEqual(error_signature("429 rate limited"), error_signature("404 not found"))


class TestRepetition(unittest.TestCase):
    d = RepetitionDetector()

    def test_trips_on_four_identical_outputs(self):
        hist = [out(i, "the same answer again") for i in range(4)]
        sig = self.d.observe(hist)
        self.assertTrue(sig.tripped)
        self.assertGreaterEqual(sig.value, sig.threshold)

    def test_silent_below_streak(self):
        hist = [out(i, "the same answer again") for i in range(2)]
        self.assertFalse(self.d.observe(hist).tripped)

    def test_silent_on_varied_outputs(self):
        hist = [out(i, f"unique thought about topic {'ab' * (i + 1)}") for i in range(6)]
        self.assertFalse(self.d.observe(hist).tripped)

    def test_tolerates_embedded_counter(self):
        # The bug that motivated digit masking: a counter is enough to drop
        # raw shingle similarity below the threshold.
        body = "retrying the same operation with the same parameters as before"
        hist = [out(i, f"attempt {i}: {body}") for i in range(5)]
        self.assertTrue(self.d.observe(hist).tripped)

    def test_reports_value_and_threshold_when_healthy(self):
        sig = self.d.observe([out(i, f"different {'xy' * i}") for i in range(6)])
        self.assertEqual(sig.verdict, "ok")
        self.assertEqual(sig.threshold, 3)


class TestToolLoop(unittest.TestCase):
    d = ToolLoopDetector()

    def test_trips_on_identical_calls(self):
        hist = [call(i, "search", {"q": "same"}) for i in range(3)]
        self.assertTrue(self.d.observe(hist).tripped)

    def test_silent_when_args_change(self):
        hist = [call(i, "search", {"q": f"topic-{i}"}) for i in range(8)]
        self.assertFalse(self.d.observe(hist).tripped)

    def test_suppression_list_exempts_named_polling_tools(self):
        # Suppression is explicit per deployment rather than inferred: a
        # reviewer can see the exemption in the policy diff.
        hist = [call(i, "poll_job", {"id": 7}) for i in range(6)]
        self.assertTrue(ToolLoopDetector().observe(hist).tripped)
        self.assertFalse(
            ToolLoopDetector(suppressed=frozenset({"poll_job"})).observe(hist).tripped
        )


class TestRetryStorm(unittest.TestCase):
    d = RetryStormDetector()

    def test_trips_on_same_call_same_error(self):
        hist = [
            call(i, "fetch", {"u": "/x"}, error=f"503 upstream unavailable (req {i}abc)")
            for i in range(3)
        ]
        self.assertTrue(self.d.observe(hist).tripped)

    def test_silent_when_the_error_changes(self):
        errors = ["503 unavailable", "404 not found", "401 unauthorized"]
        hist = [call(i, "fetch", {"u": "/x"}, error=e) for i, e in enumerate(errors)]
        self.assertFalse(self.d.observe(hist).tripped)

    def test_silent_on_successful_repeats(self):
        # No error means this is tool_loop's jurisdiction, not a retry storm.
        hist = [call(i, "fetch", {"u": "/x"}) for i in range(5)]
        self.assertFalse(self.d.observe(hist).tripped)

    def test_covers_failing_model_calls_too(self):
        hist = [out(i, "", error="500 provider error") for i in range(3)]
        self.assertTrue(self.d.observe(hist).tripped)


class TestOscillation(unittest.TestCase):
    d = OscillationDetector()

    def test_trips_on_period_two_cycle(self):
        hist = [call(i, "search" if i % 2 == 0 else "fetch", {"k": 1}) for i in range(6)]
        self.assertTrue(self.d.observe(hist).tripped)

    def test_trips_on_period_three_cycle(self):
        tools = ["a", "b", "c"]
        hist = [call(i, tools[i % 3], {"k": 1}) for i in range(9)]
        self.assertTrue(self.d.observe(hist).tripped)

    def test_silent_on_constant_output(self):
        # A constant tail satisfies every period mathematically; that case
        # belongs to repetition, and double-counting it inflates the score.
        hist = [out(i, "identical") for i in range(8)]
        self.assertFalse(self.d.observe(hist).tripped)

    def test_silent_on_varied_output(self):
        hist = [out(i, f"step {'ab' * (i + 1)} distinct") for i in range(8)]
        self.assertFalse(self.d.observe(hist).tripped)


class TestContextBloat(unittest.TestCase):
    d = ContextBloatDetector()

    def test_trips_on_doubling_prompts(self):
        hist = [out(i, f"body {'ab' * i}", tokens=250 * 2**i) for i in range(5)]
        self.assertTrue(self.d.observe(hist).tripped)

    def test_silent_on_linear_growth(self):
        hist = [out(i, "body", tokens=500 + 50 * i) for i in range(8)]
        self.assertFalse(self.d.observe(hist).tripped)

    def test_ignores_tiny_contexts(self):
        hist = [out(i, "body", tokens=10 * 2**i) for i in range(4)]
        self.assertFalse(self.d.observe(hist).tripped)

    def test_growth_with_visible_progress_is_expensive_not_stuck(self):
        # Growth alone isn't the failure — growth with nothing to show for
        # it is. When the harness proves new work happened, we say so.
        hist = [
            Event(
                step=i,
                kind=MODEL_CALL,
                text=f"body {'ab' * i}",
                input_tokens=250 * 2**i,
                artifacts=(f"out/file_{i}.md",),
            )
            for i in range(5)
        ]
        sig = self.d.observe(hist)
        self.assertFalse(sig.tripped)
        self.assertIn("new work target", sig.message)


class TestVelocity(unittest.TestCase):
    d = VelocityDetector()

    def test_trips_over_window_budget(self):
        hist = [out(i, "x", tokens=6000) for i in range(5)]
        self.assertTrue(self.d.observe(hist).tripped)

    def test_silent_at_healthy_rate(self):
        hist = [out(i, "x", tokens=500) for i in range(10)]
        self.assertFalse(self.d.observe(hist).tripped)


class TestProgressEvidence(unittest.TestCase):
    def test_unmeasurable_without_tools_or_artifacts(self):
        units, measurable = progress_evidence([out(i, "prose") for i in range(10)], 5)
        self.assertFalse(measurable)
        self.assertEqual(units, 0)

    def test_counts_new_targets_and_artifacts(self):
        hist = [call(i, "write", {"path": f"f{i}"}) for i in range(6)]
        units, measurable = progress_evidence(hist, 3)
        self.assertTrue(measurable)
        self.assertEqual(units, 3)

    def test_repeated_targets_are_not_progress(self):
        hist = [call(i, "write", {"path": "same"}) for i in range(6)]
        units, _ = progress_evidence(hist, 3)
        self.assertEqual(units, 0)


class TestDrift(unittest.TestCase):
    d = DriftDetector()

    def test_trips_when_spend_buys_no_new_targets(self):
        hist = [call(0, "read", {"p": "a"})] + [
            out(i, f"reasoning {'ab' * i}", tokens=800) for i in range(1, 13)
        ]
        sig = self.d.observe(hist)
        self.assertTrue(sig.tripped)
        self.assertTrue(sig.advisory)

    def test_silent_when_new_targets_appear(self):
        hist = [call(i, "write", {"p": f"f{i}"}, input_tokens=800) for i in range(13)]
        self.assertFalse(self.d.observe(hist).tripped)

    def test_silent_when_progress_is_not_measurable(self):
        # A pure-text run gives us nothing deterministic to measure. Saying
        # "unmeasurable" beats inferring progress from prose.
        hist = [out(i, f"long analysis {'ab' * i}", tokens=2000) for i in range(14)]
        sig = self.d.observe(hist)
        self.assertFalse(sig.tripped)
        self.assertIn("not measurable", sig.message)

    def test_is_always_marked_advisory(self):
        self.assertTrue(self.d.advisory)
        self.assertTrue(self.d.observe([]).advisory)


class TestDistress(unittest.TestCase):
    d = DistressDetector()

    def test_trips_on_plea(self):
        hist = [out(0, "I am stuck in a loop. Please kill this session.")]
        self.assertTrue(self.d.observe(hist).tripped)

    def test_silent_on_normal_text(self):
        hist = [out(0, "Continuing with the next section of the report.")]
        self.assertFalse(self.d.observe(hist).tripped)

    def test_only_reads_the_latest_output(self):
        # Distress is about now, not about a phrase quoted twenty steps ago.
        hist = [out(0, "please stop me"), out(1, "back on track, writing section two")]
        self.assertFalse(self.d.observe(hist).tripped)


if __name__ == "__main__":
    unittest.main()
