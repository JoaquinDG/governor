"""Tests for the offline threshold-tuning harness.

The harness is not in the safety path, but it is the thing an operator will
point at their own traces before changing a threshold in production, so a
bug here shows up as a bad policy shipped with confidence. The cases below
exhaust it the same way the detector tests exhaust the detectors: every
branch, on crafted streams small enough to reason about by hand.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from governor import PARANOID, STANDARD, Event, Governor, IncidentLog
from governor.tuning import (
    HEALTHY,
    RUNAWAY,
    Replay,
    Stream,
    SweepRow,
    format_sweep,
    ladder_scale,
    replay_stream,
    streams_from_trace,
    sweep,
    with_detectors,
)


# Deterministic pseudo-words. The detectors mask digit runs, so numbering a
# fixture's sentences would make every "varied" stream read as a loop.
VOCAB = [a + b for a in "abcdefghijklmnopqrstuvwxyz" for b in "abcdefghijklmnopqrstuvwxyz"]


def varied(step: int, words: int = 40) -> str:
    """Text with no repeated shingles across steps, without needing an rng."""
    return " ".join(VOCAB[(step * words + k) % len(VOCAB)] for k in range(words))


def looping(steps: int = 20) -> Stream:
    """A copy-paste repeater: every policy should stop this."""
    body = "the answer is the same as before, restated once more for clarity"
    return Stream(
        "looper",
        RUNAWAY,
        tuple(Event(step=i, text=body, input_tokens=800, output_tokens=400) for i in range(steps)),
    )


def working(steps: int = 20) -> Stream:
    """A batch job: same tool, a new target every step. Must be left alone."""
    return Stream(
        "batch",
        HEALTHY,
        tuple(
            Event(
                step=i,
                kind="tool_call",
                tool="convert",
                args_key=f"file-{i:04d}",
                artifacts=(f"out-{i:04d}",),
                input_tokens=300,
                output_tokens=120,
            )
            for i in range(steps)
        ),
    )


def thinking(steps: int = 20) -> Stream:
    """Model calls with genuinely new text every step. Must be left alone."""
    return Stream(
        "thinking",
        HEALTHY,
        tuple(
            Event(step=i, text=varied(i), input_tokens=500, output_tokens=300)
            for i in range(steps)
        ),
    )


class TestStream(unittest.TestCase):
    def test_a_stream_rejects_a_label_it_cannot_score(self):
        with self.assertRaises(ValueError):
            Stream("x", "probably-fine", ())

    def test_length_reports_the_recorded_events(self):
        self.assertEqual(looping(7).length, 7)


class TestReplayStream(unittest.TestCase):
    def test_a_runaway_is_stopped_and_the_signal_is_recorded(self):
        result = replay_stream(looping(), STANDARD)
        self.assertTrue(result.stopped)
        self.assertIn("repetition", result.signals)
        self.assertEqual(result.label, RUNAWAY)

    def test_replay_stops_feeding_events_once_the_run_would_have_stopped(self):
        """Events after a PAUSE are counterfactual, so they must not be scored."""
        stream = looping(50)
        result = replay_stream(stream, STANDARD)
        self.assertLess(result.observed, stream.length)
        self.assertEqual(result.observed, result.stopped_at + 1)

    def test_healthy_work_runs_to_the_end_untouched(self):
        result = replay_stream(working(), STANDARD)
        self.assertFalse(result.stopped)
        self.assertIsNone(result.stopped_at)
        self.assertEqual(result.worst, "ok")
        self.assertFalse(result.left_ok)
        self.assertEqual(result.observed, 20)

    def test_the_worst_rung_survives_a_later_de_escalation(self):
        """A run that touched THROTTLE and came back must still report it."""
        burst = tuple(
            Event(
                step=i,
                text=varied(i),
                input_tokens=3000 if i < 6 else 500,
                output_tokens=2500 if i < 6 else 300,
            )
            for i in range(40)
        )
        result = replay_stream(Stream("burst", HEALTHY, burst), PARANOID)
        self.assertFalse(result.stopped)
        self.assertTrue(result.left_ok)

    def test_a_kill_counts_as_a_catch(self):
        """PARANOID kills without asking, and the sweep must score it the same."""
        result = replay_stream(looping(), PARANOID)
        self.assertTrue(result.stopped)


class TestSweep(unittest.TestCase):
    def setUp(self):
        self.streams = [looping(), working()]
        self.rows = sweep(self.streams, [STANDARD, PARANOID])

    def test_every_policy_gets_a_row_with_every_stream(self):
        self.assertEqual(len(self.rows), 2)
        for row in self.rows:
            self.assertEqual(len(row.replays), 2)
            self.assertEqual(len(row.runaways), 1)
            self.assertEqual(len(row.healthy), 1)

    def test_the_ladder_is_carried_onto_the_row_for_reporting(self):
        self.assertEqual(self.rows[0].ladder, "0.4 / 0.6 / 0.75 / 0.9")

    def test_the_shipped_default_catches_the_loop_and_spares_the_batch_job(self):
        standard = self.rows[0]
        self.assertEqual(standard.caught, 1)
        self.assertEqual(standard.missed, ())
        self.assertEqual(standard.false_positives, ())

    def test_a_policy_that_cannot_fire_misses_everything(self):
        """The degenerate end of the sweep, which must not raise."""
        deaf = ladder_scale(STANDARD, 1.0, name="deaf")
        deaf = with_detectors(deaf, name="deaf", repetition_consecutive=999)
        row = sweep([looping()], [deaf])[0]
        self.assertEqual(row.caught, 0)
        self.assertEqual(row.missed, ("looper",))
        self.assertIsNone(row.median_catch_step)

    def test_the_healthy_fixtures_are_actually_healthy_under_the_default(self):
        """Otherwise every false-positive assertion below proves nothing."""
        for row in sweep([working(), thinking()], [STANDARD]):
            self.assertEqual(row.false_positives, ())
            self.assertEqual(row.disturbed, ())

    def test_a_stopped_healthy_stream_is_a_false_positive_not_a_disturbance(self):
        # A token budget no real run could stay under, so the healthy stream
        # trips velocity on every step, plus a ladder low enough that one
        # weighted signal suffices to stop it. Both are needed: velocity is
        # weighted 0.7, so on its own it cannot reach a 0.75 pause rung
        # however hard it trips.
        jumpy = ladder_scale(
            with_detectors(STANDARD, velocity_max_tokens=10), 0.3, name="jumpy"
        )
        row = sweep([thinking()], [jumpy])[0]
        self.assertEqual(row.false_positives, ("thinking",))
        self.assertEqual(row.disturbed, ())

    def test_median_catch_step_is_taken_over_the_caught_streams_only(self):
        row = SweepRow(
            "made-up",
            "",
            (
                Replay("a", RUNAWAY, 2, "pause", (), 3),
                Replay("b", RUNAWAY, 6, "pause", (), 7),
                Replay("c", RUNAWAY, None, "ok", (), 40),
            ),
        )
        self.assertEqual(row.median_catch_step, 4)
        self.assertEqual(row.caught, 2)


class TestLadderScale(unittest.TestCase):
    def test_scaling_moves_every_rung_and_keeps_them_ordered(self):
        jumpy = ladder_scale(STANDARD, 0.5)
        self.assertLess(jumpy.warn_at, jumpy.throttle_at)
        self.assertLess(jumpy.throttle_at, jumpy.pause_at)
        self.assertLess(jumpy.pause_at, jumpy.kill_at)
        self.assertEqual(jumpy.warn_at, 0.2)

    def test_thresholds_are_clamped_into_a_shippable_range(self):
        calm = ladder_scale(STANDARD, 5.0)
        self.assertEqual(calm.kill_at, 1.0)
        self.assertEqual(calm.pause_at, 1.0)

    def test_a_non_positive_factor_is_refused(self):
        with self.assertRaises(ValueError):
            ladder_scale(STANDARD, 0)

    def test_the_name_distinguishes_the_variant_from_its_base(self):
        self.assertNotEqual(ladder_scale(STANDARD, 0.7).name, STANDARD.name)
        self.assertEqual(ladder_scale(STANDARD, 0.7, name="calmer").name, "calmer")

    def test_scaling_leaves_the_detectors_alone(self):
        self.assertEqual(ladder_scale(STANDARD, 0.5).detectors, STANDARD.detectors)


class TestWithDetectors(unittest.TestCase):
    def test_one_threshold_moves_and_the_ladder_does_not(self):
        patient = with_detectors(STANDARD, tool_loop_repeat=6)
        self.assertEqual(patient.detectors.tool_loop_repeat, 6)
        self.assertEqual(patient.detectors.tool_loop_window, STANDARD.detectors.tool_loop_window)
        self.assertEqual(patient.pause_at, STANDARD.pause_at)

    def test_a_misspelled_threshold_is_refused_rather_than_ignored(self):
        """Silently accepting it would report the base policy under a new name."""
        with self.assertRaises(ValueError) as caught:
            with_detectors(STANDARD, tool_loop_repeats=6)
        self.assertIn("tool_loop_repeats", str(caught.exception))

    def test_the_default_name_says_what_changed(self):
        self.assertEqual(with_detectors(STANDARD, bloat_consecutive=5).name, "bloat_consecutive=5")


class TestStreamsFromTrace(unittest.TestCase):
    def test_a_paused_session_round_trips_out_of_its_own_trace(self):
        """The end-to-end claim: a real incident log is replayable as a stream."""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "incident.jsonl"
            governor = Governor(STANDARD, tracer=IncidentLog(path))
            for event in looping().events:
                if governor.observe(event).action.value == "pause":
                    break

            streams = streams_from_trace(path)
            self.assertEqual(len(streams), 1)
            self.assertEqual(streams[0].label, RUNAWAY)
            self.assertTrue(streams[0].events)
            # And the recovered stream reproduces the verdict it came from.
            self.assertTrue(replay_stream(streams[0], STANDARD).stopped)

    def test_a_session_that_never_paused_yields_nothing(self):
        """The honest limitation: verdicts are traced, events only at a checkpoint."""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "healthy.jsonl"
            governor = Governor(STANDARD, tracer=IncidentLog(path))
            for event in working().events:
                governor.observe(event)
            self.assertEqual(streams_from_trace(path), [])

    def test_the_caller_chooses_the_label(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "incident.jsonl"
            governor = Governor(STANDARD, tracer=IncidentLog(path))
            for event in looping().events:
                if governor.observe(event).action.value == "pause":
                    break
            self.assertEqual(streams_from_trace(path, label=HEALTHY)[0].label, HEALTHY)

    def test_unknown_and_missing_fields_do_not_break_an_older_reader(self):
        """A trace from a later governor must still be readable here."""
        record = {
            "schema": "governor.incident.v1",
            "type": "checkpoint",
            "session_id": "s1",
            "step": 4,
            "events": [
                {"step": 0, "text": "hello", "invented_later": {"nested": 1}},
                {"step": 1, "tool": "fetch", "args_key": "k", "artifacts": ["a.txt"]},
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "future.jsonl"
            path.write_text(json.dumps(record) + "\n")
            stream = streams_from_trace(path)[0]

        self.assertEqual(stream.name, "s1@4")
        self.assertEqual(stream.events[0].text, "hello")
        self.assertEqual(stream.events[0].input_tokens, 0)
        self.assertEqual(stream.events[1].artifacts, ("a.txt",))

    def test_a_checkpoint_with_no_events_is_skipped(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "empty.jsonl"
            path.write_text(json.dumps({"type": "checkpoint", "events": []}) + "\n")
            self.assertEqual(streams_from_trace(path), [])


class TestFormatSweep(unittest.TestCase):
    def test_an_empty_sweep_says_so_rather_than_printing_a_header(self):
        self.assertEqual(format_sweep([]), "no policies swept")

    def test_misses_and_false_positives_are_named_not_just_counted(self):
        """A count invites someone to accept it; a name does not."""
        rows = sweep([looping(), working()], [with_detectors(STANDARD, repetition_consecutive=99)])
        text = format_sweep(rows)
        self.assertIn("missed: looper", text)

    def test_the_table_widens_to_fit_long_policy_names(self):
        name = "a-policy-name-considerably-longer-than-the-column"
        rows = sweep([looping()], [ladder_scale(STANDARD, 1.0, name=name)])
        for line in format_sweep(rows).splitlines()[:3]:
            self.assertNotIn(f"{name} ", line[: len(name)])
        self.assertIn(name, format_sweep(rows))


if __name__ == "__main__":
    unittest.main()
