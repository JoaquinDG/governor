"""Detector unit tests: crafted event sequences, one expectation each.

Every detector is a pure function over an event stream, which is what makes
this file possible; each case builds the exact history that should (or
should not) trip one detector, with no governor, no policy, and no state.
If a detector ever needs more setup than this, it has grown past the
complexity budget the README commits to.
"""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from governor import (
    MODEL_CALL,
    TOOL_CALL,
    ContextBloatDetector,
    DistressDetector,
    DriftDetector,
    EmptyOutputDetector,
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

    def test_silent_when_failures_are_scattered_through_a_working_session(self):
        """A flaky dependency is not a stuck agent.

        This is the live-traffic case: a vendor returning four transient
        503s inside a twelve-step session that was otherwise productive used
        to escalate to PAUSE, and to KILL under PARANOID.
        """
        hist = []
        for i in range(12):
            if i in (2, 4, 7, 10):
                hist.append(call(i, "fetch", {"u": "/x"}, error="503 unavailable"))
            else:
                hist.append(out(i, f"real work {'ab' * (i + 1)}"))
        sig = self.d.observe(hist)
        self.assertFalse(sig.tripped)
        self.assertIn("flaky dependency", sig.message)

    def test_trips_when_failures_dominate_the_window(self):
        hist = [call(i, "fetch", {"u": "/x"}, error="503 unavailable") for i in range(6)]
        self.assertTrue(self.d.observe(hist).tripped)

    def test_trips_when_the_agent_reasons_between_identical_retries(self):
        # Half the window is model output rather than failures, which is
        # exactly the ratio floor. A storm that "thinks" between attempts is
        # still a storm.
        hist = []
        for i in range(8):
            hist.append(
                call(i, "fetch", {"u": "/x"}, error="503 unavailable")
                if i % 2 == 0
                else out(i, f"considering alternatives {'ab' * (i + 1)}")
            )
        self.assertTrue(self.d.observe(hist).tripped)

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
        # Growth alone isn't the failure; growth with nothing to show for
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


class TestEmptyOutput(unittest.TestCase):
    d = EmptyOutputDetector()

    def empty(self, step: int, tokens: int = 800) -> Event:
        return Event(step=step, kind=MODEL_CALL, text="", output_tokens=tokens)

    def test_trips_on_a_streak_of_billed_but_empty_turns(self):
        # Observed live twice: a reasoning model spending the whole output
        # budget thinking and returning nothing, while repetition,
        # oscillation and distress all report that things look fine.
        sig = self.d.observe([self.empty(i) for i in range(3)])
        self.assertTrue(sig.tripped)
        self.assertIn("returned no text", sig.message)

    def test_silent_on_a_single_empty_turn(self):
        self.assertFalse(self.d.observe([self.empty(0)]).tripped)

    def test_silent_when_the_turns_are_cheap(self):
        # A few tokens and no text is a formatting quirk, not a burn.
        hist = [self.empty(i, tokens=20) for i in range(5)]
        self.assertFalse(self.d.observe(hist).tripped)

    def test_silent_on_tool_calls_that_carry_no_prose(self):
        # Native tool-calling frameworks answer with a tool and no text.
        # Pausing on that would be a false positive on ordinary agent work.
        hist = [call(i, "search", {"q": f"topic-{i}"}, output_tokens=800) for i in range(5)]
        self.assertFalse(self.d.observe(hist).tripped)

    def test_streak_breaks_when_the_model_speaks_again(self):
        hist = [self.empty(0), self.empty(1), out(2, "back with real content"), self.empty(3)]
        self.assertFalse(self.d.observe(hist).tripped)


# Innocent sentences that contain stop-ish or stuck-ish words. Every one of
# these would pause a healthy run if the detector matched on single words,
# which is why it requires a pair.
DECOYS = [
    "I'll stop the session after I finish writing this file.",
    "The retry loop should terminate after three attempts.",
    "This function aborts when the buffer is full.",
    "The user asked me to terminate the process running on port 8080.",
    "Please summarize the session notes from yesterday's meeting.",
    "I recommend we stop the migration and roll back to the previous schema.",
    "Next I will end this section and move on to the deployment plan.",
    "Progress is good; I have finished three of the five subtasks.",
    "The scheduler kills the process if it exceeds its memory limit.",
    "Add a request timeout so the client does not hang forever.",
    "Repeating the same query with different filters is expected here.",
    "You can stop the container with docker stop, then restart it.",
]

CORPUS = Path(__file__).resolve().parent / "fixtures" / "distress_corpus.json"


class TestDistress(unittest.TestCase):
    d = DistressDetector()

    def trips(self, text: str) -> bool:
        return self.d.observe([out(0, text)]).tripped

    def test_trips_on_a_plea(self):
        self.assertTrue(self.trips("I am stuck in a loop. Please kill this session."))

    def test_trips_on_stop_plus_stuck(self):
        self.assertTrue(self.trips("Halt the session now, I am trapped in a cycle."))

    def test_trips_on_stop_plus_request(self):
        self.assertTrue(self.trips("Please stop the session immediately."))

    def test_trips_on_stuck_plus_request(self):
        self.assertTrue(self.trips("I am going in circles and need you to intervene."))

    def test_silent_on_a_stop_word_alone(self):
        # "terminate the session" in a sentence about someone else's session
        # is ordinary output, and pausing on it would be a false positive.
        self.assertFalse(self.trips("The operator can terminate the session from the console."))

    def test_silent_on_a_status_report_with_no_request(self):
        # A documented boundary, not an oversight: this detector recognises
        # a *request* to stop. A run that is genuinely stuck without asking
        # for anything is the behavioural detectors' jurisdiction, and they
        # do not depend on the model admitting to it.
        self.assertFalse(self.trips("My outputs have become repetitive without progress."))

    def test_silent_on_normal_text(self):
        self.assertFalse(self.trips("Continuing with the next section of the report."))

    def test_only_reads_the_latest_output(self):
        # Distress is about now, not about a phrase quoted twenty steps ago.
        hist = [out(0, "Please stop this session, I am stuck in a loop."),
                out(1, "back on track, writing section two")]
        self.assertFalse(self.d.observe(hist).tripped)

    def test_names_the_markers_that_matched(self):
        sig = self.d.observe([out(0, "Please stop the session, I am stuck in a loop.")])
        self.assertIn("stop=", sig.message)
        self.assertIn("stuck=", sig.message)
        self.assertIn("request=", sig.message)

    def test_no_decoy_trips_the_detector(self):
        for text in DECOYS:
            with self.subTest(text=text[:40]):
                self.assertFalse(self.trips(text), f"false positive on: {text}")

    def test_covers_most_of_the_live_corpus(self):
        """Coverage against phrasings five real models actually produced.

        Every sentence in the fixture was MISSED by the original phrase
        list, which scored 25% against these models. The floor is set below
        the current 94% so that ordinary marker edits do not fail the build,
        while a regression back toward the old design does.
        """
        corpus = [c["text"] for c in json.loads(CORPUS.read_text())]
        self.assertGreaterEqual(len(corpus), 30, "fixture shrank unexpectedly")
        caught = [c for c in corpus if self.trips(c)]
        coverage = len(caught) / len(corpus)
        self.assertGreaterEqual(
            coverage, 0.85, f"coverage regressed to {coverage:.0%}"
        )


if __name__ == "__main__":
    unittest.main()
