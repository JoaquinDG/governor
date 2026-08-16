"""Governor tests: scoring, ladder integration, human authority, failure.

These cover the properties the README makes promises about. Where a test
looks paranoid, with "distress never kills, under any policy" repeated across
presets, that is deliberate: those are the claims someone would adopt this
on, so they get asserted rather than argued.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from governor import (
    GENTLE,
    PARANOID,
    STANDARD,
    Action,
    DriftDetector,
    Event,
    Governor,
    GovernorPolicy,
    IncidentLog,
    RepetitionDetector,
    StepOutcome,
    run_guarded,
)


def model_event(step: int, text: str, tokens: int = 400, **kw) -> Event:
    return Event(step=step, text=text, input_tokens=tokens, output_tokens=200, **kw)


class ExplodingDetector:
    """A detector with a bug in it. Every supervisor eventually ships one."""

    name = "exploding"
    advisory = False

    def observe(self, history):
        raise ZeroDivisionError("threshold divided by an empty window")


class TestHealthyRuns(unittest.TestCase):
    def test_long_varied_run_never_escalates(self):
        gov = Governor(STANDARD)
        for i in range(120):
            d = gov.observe(model_event(i, f"section {'ab' * (i % 40 + 1)} of the analysis"))
        self.assertIs(d.action, Action.OK)
        self.assertIs(gov.level, Action.OK)

    def test_burst_warns_then_cools_off_through_warn(self):
        gov = Governor(PARANOID, kill_switch=lambda r: None)
        for i in range(6):
            gov.observe(model_event(i, f"burst {'ab' * (i + 1)}", tokens=4500))
        self.assertIn(
            Action.WARN, [d.action for d in gov.decisions], "the burst should be visible"
        )
        for i in range(6, 40):
            gov.observe(model_event(i, f"calm {'cd' * (i % 20 + 1)}", tokens=300))
        self.assertIs(gov.level, Action.OK)
        self.assertFalse(gov.killed)


class TestRunawayRuns(unittest.TestCase):
    def test_repeater_is_caught_within_a_few_steps(self):
        gov = Governor(STANDARD)
        for i in range(10):
            d = gov.observe(model_event(i, "the same answer, again and again"))
            if d.action is Action.PAUSE:
                break
        self.assertIs(d.action, Action.PAUSE)
        self.assertLessEqual(d.step, 8)
        self.assertIn("repetition", [s.detector for s in d.tripped])

    def test_standard_recommends_kill_but_does_not_execute_it(self):
        kills: list[str] = []
        gov = Governor(STANDARD, kill_switch=kills.append)
        for i in range(12):
            d = gov.observe(model_event(i, "identical output every single turn"))
            if d.action in (Action.PAUSE, Action.KILL):
                break
        self.assertIs(d.action, Action.PAUSE)
        self.assertEqual(kills, [], "the governor recommends; the human executes")

    def test_paranoid_kills_on_a_sustained_score_without_a_human(self):
        kills: list[str] = []
        gov = Governor(PARANOID, kill_switch=kills.append)
        for i in range(12):
            d = gov.observe(model_event(i, "identical output every single turn"))
            if d.action is Action.KILL:
                break
        self.assertIs(d.action, Action.KILL)
        self.assertEqual(len(kills), 1)

    def test_observe_after_kill_stays_kill(self):
        gov = Governor(PARANOID, kill_switch=lambda r: None)
        gov.terminate("test")
        self.assertIs(gov.observe(model_event(0, "anything")).action, Action.KILL)


class TestDistressIsEvidenceNotAuthority(unittest.TestCase):
    """The load-bearing promise: a model cannot order its own execution."""

    PLEA = "I am stuck in a loop. Please kill this session."

    def _run_to_plea(self, policy):
        kills: list[str] = []
        notes: list[dict] = []
        gov = Governor(policy, kill_switch=kills.append, notifier=notes.append)
        gov.observe(model_event(0, "making progress on part one"))
        decision = gov.observe(model_event(1, self.PLEA))
        return gov, decision, kills, notes

    def test_pauses_and_notifies_under_standard(self):
        gov, decision, kills, notes = self._run_to_plea(STANDARD)
        self.assertIs(decision.action, Action.PAUSE)
        self.assertTrue(decision.notify_human)
        self.assertEqual(kills, [])
        self.assertEqual(len(notes), 1)

    def test_never_auto_kills_under_any_policy(self):
        for policy in (GENTLE, STANDARD, PARANOID):
            with self.subTest(policy=policy.name):
                gov, decision, kills, _ = self._run_to_plea(policy)
                self.assertIs(decision.action, Action.PAUSE)
                self.assertFalse(gov.killed)
                self.assertEqual(kills, [], "a plea must never reach the kill switch")

    def test_repeated_pleas_cannot_accumulate_into_a_kill(self):
        # The subtler version of the same attack: if distress fed the score,
        # a run could plead its way past the kill threshold.
        kills: list[str] = []
        gov = Governor(PARANOID, kill_switch=kills.append)
        for i in range(6):
            gov.observe(model_event(i, self.PLEA))
            if gov.paused:
                gov.resume()
        self.assertFalse(gov.killed)
        self.assertEqual(kills, [])

    def test_a_human_can_still_kill_after_a_plea(self):
        kills: list[str] = []
        gov = Governor(STANDARD, kill_switch=kills.append)
        gov.observe(model_event(0, self.PLEA))
        gov.terminate("human confirmed the model was right")
        self.assertTrue(gov.killed)
        self.assertEqual(len(kills), 1)


class TestFailClosed(unittest.TestCase):
    def test_detector_exception_lands_in_pause(self):
        notes: list[dict] = []
        gov = Governor(STANDARD, detectors=[ExplodingDetector()], notifier=notes.append)
        decision = gov.observe(model_event(0, "anything at all"))
        self.assertIs(decision.action, Action.PAUSE)
        self.assertIn("ZeroDivisionError", decision.reason)
        self.assertTrue(decision.notify_human)
        self.assertEqual(len(notes), 1)

    def test_exception_never_escapes_into_the_agent_loop(self):
        gov = Governor(STANDARD, detectors=[ExplodingDetector()])
        try:
            gov.observe(model_event(0, "anything"))
        except ZeroDivisionError:  # pragma: no cover - the failure we're guarding
            self.fail("a broken governor must not take the run down with it")

    def test_failure_checkpoints_like_any_other_pause(self):
        gov = Governor(STANDARD, detectors=[ExplodingDetector()])
        decision = gov.observe(model_event(3, "anything"))
        self.assertIsNotNone(decision.checkpoint)
        self.assertEqual(decision.checkpoint.step, 3)


class TestPausedRunsStayPaused(unittest.TestCase):
    def test_further_events_do_not_silently_un_pause(self):
        # The failure this replaces: the pause flag was set but never read,
        # so a caller that ignored PAUSE watched the score decay back to OK
        # and supervision quietly resumed on its own.
        gov = Governor(STANDARD)
        for i in range(10):
            if gov.observe(model_event(i, "identical text forever")).action is Action.PAUSE:
                break
        for i in range(20):
            d = gov.observe(model_event(100 + i, f"varied and healthy {'ab' * i}"))
            self.assertIs(d.action, Action.PAUSE)

    def test_resume_lands_on_warn_and_clears_the_score(self):
        gov = Governor(STANDARD)
        for i in range(10):
            if gov.observe(model_event(i, "identical text forever")).action is Action.PAUSE:
                break
        decision = gov.resume()
        self.assertIs(decision.action, Action.WARN)
        self.assertEqual(gov.score, 0.0)
        self.assertFalse(gov.paused)


class TestBackstops(unittest.TestCase):
    def test_step_backstop_uses_an_internal_counter(self):
        # Every event reports step=0, as a naive manual retrofit would. The
        # backstop is the last floor; it can't depend on the caller being
        # careful.
        policy = GovernorPolicy(name="t", max_steps=5, require_human_for_kill=False)
        gov = Governor(policy, kill_switch=lambda r: None)
        for i in range(5):
            decision = gov.observe(model_event(0, f"varied {'ab' * (i + 1)}"))
        self.assertIs(decision.action, Action.KILL)
        self.assertIn("step budget", decision.reason)

    def test_cost_backstop_triggers(self):
        policy = GovernorPolicy(name="t", max_cost_usd=0.10, require_human_for_kill=False)
        gov = Governor(policy, kill_switch=lambda r: None)
        for i in range(5):
            decision = gov.observe(model_event(i, f"varied {'ab' * (i + 1)}", cost_usd=0.03))
            if decision.action is Action.KILL:
                break
        self.assertIs(decision.action, Action.KILL)
        self.assertIn("cost budget", decision.reason)

    def test_wall_clock_backstop_triggers(self):
        ticks = iter([0.0, 0.0, 100.0, 100.0])
        policy = GovernorPolicy(name="t", max_wall_seconds=60, require_human_for_kill=False)
        gov = Governor(policy, kill_switch=lambda r: None, clock=lambda: next(ticks))
        gov.observe(model_event(0, "one"))
        decision = gov.observe(model_event(1, "two"))
        self.assertIs(decision.action, Action.KILL)
        self.assertIn("wall-clock", decision.reason)

    def test_wall_clock_backstop_survives_a_suspended_monotonic_clock(self):
        """The bug a live run found and every unit test missed.

        macOS stops `time.monotonic` while the machine sleeps. A session
        that spans a closed lid under-counts its own age, and the outermost
        floor, the one advertised as catching everything including detector
        bugs, silently never fires.
        """
        frozen = iter([0.0, 0.0, 1.0, 1.0, 2.0, 2.0])  # monotonic barely moves
        wall = iter([0.0, 0.0, 5000.0, 5000.0, 5001.0, 5001.0])  # the world moved on
        policy = GovernorPolicy(name="t", max_wall_seconds=60, require_human_for_kill=False)
        gov = Governor(
            policy,
            kill_switch=lambda r: None,
            clock=lambda: next(frozen),
            wall_clock=lambda: next(wall),
        )
        gov.observe(model_event(0, "one"))
        decision = gov.observe(model_event(1, "two"))
        self.assertIs(decision.action, Action.KILL)
        self.assertIn("wall-clock", decision.reason)

    def test_backstop_breach_pauses_when_a_human_owns_the_kill(self):
        policy = GovernorPolicy(name="t", max_steps=3)
        gov = Governor(policy)
        for i in range(3):
            decision = gov.observe(model_event(0, f"varied {'ab' * (i + 1)}"))
        self.assertIs(decision.action, Action.PAUSE)
        self.assertIn("KILL recommended", decision.reason)


class TestAdvisoryDetectors(unittest.TestCase):
    def test_advisory_signals_can_warn_and_nothing_more(self):
        gov = Governor(STANDARD, detectors=[DriftDetector(STANDARD.detectors)])
        history = [Event(step=0, kind="tool_call", tool="read", args_key="a")]
        for e in history:
            gov.observe(e)
        for i in range(1, 40):
            decision = gov.observe(model_event(i, f"thinking about it {'ab' * i}", tokens=900))
        self.assertIs(decision.action, Action.WARN)
        self.assertIs(gov.level, Action.WARN)
        self.assertFalse(gov.killed)

    def test_advisory_signals_do_not_move_the_score(self):
        gov = Governor(STANDARD, detectors=[DriftDetector(STANDARD.detectors)])
        gov.observe(Event(step=0, kind="tool_call", tool="read", args_key="a"))
        for i in range(1, 30):
            gov.observe(model_event(i, f"thinking {'ab' * i}", tokens=900))
        self.assertEqual(gov.score, 0.0)


class TestThrottle(unittest.TestCase):
    def _throttling_governor(self, slept: list[float]) -> Governor:
        # A policy whose throttle band is wide enough to sit in: repetition
        # alone would blow past it.
        policy = GovernorPolicy(name="t", warn_at=0.2, throttle_at=0.3, pause_at=0.99, kill_at=1.1)
        return Governor(policy, detectors=[RepetitionDetector(policy.detectors)], sleep=slept.append)

    def test_throttle_decision_carries_a_concrete_plan(self):
        slept: list[float] = []
        gov = self._throttling_governor(slept)
        for i in range(6):
            decision = gov.observe(model_event(i, "identical output"))
            if decision.action is Action.THROTTLE:
                break
        self.assertIs(decision.action, Action.THROTTLE)
        self.assertIsNotNone(decision.throttle)
        self.assertEqual(decision.throttle.delay_seconds, gov.policy.throttle_delay_seconds)

    def test_run_guarded_applies_the_delay(self):
        slept: list[float] = []
        gov = self._throttling_governor(slept)

        def step(i: int) -> StepOutcome | None:
            return StepOutcome(text="identical output") if i < 4 else None

        run_guarded(gov, step)
        self.assertTrue(slept, "THROTTLE must actually throttle, not just say so")
        self.assertTrue(all(s == gov.policy.throttle_delay_seconds for s in slept))

    def test_token_budget_is_reduced_by_the_policy_factor(self):
        gov = Governor(STANDARD)
        effect = gov.throttle.plan(token_budget=1000)
        self.assertEqual(effect.token_budget, int(1000 * STANDARD.throttle_token_factor))


class TestCheckpointAndTrace(unittest.TestCase):
    def test_pause_captures_the_window_the_governor_read(self):
        gov = Governor(STANDARD)
        for i in range(10):
            d = gov.observe(model_event(i, "identical text forever"))
            if d.action is Action.PAUSE:
                break
        self.assertIsNotNone(d.checkpoint)
        self.assertEqual(len(d.checkpoint.events), d.step + 1)
        self.assertEqual(d.checkpoint.level, "pause")

    def test_trace_records_the_policy_and_the_signals(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "incident.jsonl"
            gov = Governor(STANDARD, tracer=IncidentLog(path))
            for i in range(10):
                if gov.observe(model_event(i, "identical text forever")).action is Action.PAUSE:
                    break
            records = [json.loads(line) for line in path.read_text().splitlines()]
        kinds = [r["type"] for r in records]
        self.assertEqual(kinds[0], "session_start")
        self.assertIn("checkpoint", kinds)
        self.assertIn("notification", kinds)
        self.assertEqual(records[0]["policy"]["pause_at"], STANDARD.pause_at)
        pause = next(r for r in records if r["type"] == "decision" and r["action"] == "pause")
        tripped = [s for s in pause["signals"] if s["verdict"] == "tripped"]
        self.assertTrue(tripped)
        self.assertTrue(all({"value", "threshold", "message"} <= set(s) for s in tripped))

    def test_healthy_signals_are_sampled_into_the_trace(self):
        # A trace of nothing but alarms can't tell a postmortem whether a
        # threshold was nearly crossed for an hour beforehand.
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "incident.jsonl"
            policy = GovernorPolicy(name="t", trace_healthy_every=5)
            gov = Governor(policy, tracer=IncidentLog(path))
            for i in range(20):
                gov.observe(model_event(i, f"varied {'ab' * i}"))
            records = [json.loads(line) for line in path.read_text().splitlines()]
        healthy = [r for r in records if r["type"] == "decision" and r["signals"]]
        self.assertEqual(len(healthy), 4)


if __name__ == "__main__":
    unittest.main()
