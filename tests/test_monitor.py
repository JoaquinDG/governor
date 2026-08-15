"""Unit tests for the Watchdog: scoring, ladder, human authority, backstops."""

from __future__ import annotations

import random
import unittest
from string import ascii_lowercase

from governor import (
    PARANOID,
    RANK,
    STANDARD,
    Action,
    Event,
    WatchPolicy,
    Watchdog,
)


# Letter-only pseudo-words (see test_detectors for why not digits).
VOCAB = [a + b for a in ascii_lowercase for b in ascii_lowercase]


def varied_text(rng: random.Random, words: int = 40) -> str:
    return " ".join(rng.choice(VOCAB) for _ in range(words))


def healthy_run(dog: Watchdog, steps: int, seed: int = 1, tokens: int = 800) -> None:
    rng = random.Random(seed)
    for i in range(steps):
        dog.observe(
            Event(step=i, text=varied_text(rng), input_tokens=tokens, output_tokens=tokens // 2)
        )


class TestHealthyRuns(unittest.TestCase):
    def test_long_healthy_run_never_escalates(self):
        dog = Watchdog(STANDARD)
        healthy_run(dog, 60)
        worst = max(RANK[d.action] for d in dog.decisions)
        self.assertLessEqual(worst, RANK[Action.WARN])
        self.assertFalse(dog.killed)
        self.assertFalse(dog.paused)


class TestRunawayDetection(unittest.TestCase):
    def test_repeater_paused_fast_under_standard(self):
        dog = Watchdog(STANDARD)
        actions = []
        for i in range(10):
            d = dog.observe(Event(step=i, text="identical output, repeated verbatim, forever and ever"))
            actions.append(d.action)
            if d.action in (Action.PAUSE, Action.KILL):
                break
        self.assertIn(actions[-1], (Action.PAUSE, Action.KILL))
        self.assertLessEqual(len(actions), 8)

    def test_standard_pauses_and_recommends_kill_but_does_not_execute(self):
        kills: list[str] = []
        dog = Watchdog(STANDARD, kill_switch=kills.append)
        decisions = [
            dog.observe(Event(step=i, text="loop loop loop loop loop loop loop loop"))
            for i in range(8)
        ]
        # First intervention is a PAUSE on the ladder...
        first_pause = next(d for d in decisions if d.action is Action.PAUSE)
        self.assertLessEqual(first_pause.step, 5)
        # ...and sustained criticality escalates to an explicit KILL
        # recommendation — still without executing it.
        self.assertTrue(any("KILL recommended" in d.reason for d in decisions))
        self.assertEqual(kills, [])  # human hasn't decided yet
        self.assertTrue(dog.paused)
        self.assertFalse(dog.killed)

    def test_human_terminate_pulls_the_plug(self):
        kills: list[str] = []
        dog = Watchdog(STANDARD, kill_switch=kills.append)
        for i in range(10):
            d = dog.observe(Event(step=i, text="loop loop loop loop loop loop loop loop"))
            if d.action is Action.PAUSE:
                break
        final = dog.terminate("looks runaway to me")
        self.assertEqual(final.action, Action.KILL)
        self.assertTrue(dog.killed)
        self.assertEqual(len(kills), 1)
        self.assertIn("runaway", kills[0])

    def test_paranoid_kills_without_human(self):
        kills: list[str] = []
        dog = Watchdog(PARANOID, kill_switch=kills.append)
        for i in range(10):
            d = dog.observe(Event(step=i, text="loop loop loop loop loop loop loop loop"))
            if d.action is Action.KILL:
                break
        self.assertEqual(d.action, Action.KILL)
        self.assertTrue(dog.killed)
        self.assertEqual(len(kills), 1)

    def test_observe_after_kill_stays_kill(self):
        dog = Watchdog(PARANOID)
        for i in range(10):
            d = dog.observe(Event(step=i, text="loop loop loop loop loop loop loop loop"))
            if d.action is Action.KILL:
                break
        d2 = dog.observe(Event(step=99, text="still going?"))
        self.assertEqual(d2.action, Action.KILL)


class TestDistressCalls(unittest.TestCase):
    def test_distress_pauses_immediately_with_reason(self):
        kills: list[str] = []
        dog = Watchdog(STANDARD, kill_switch=kills.append)
        dog.observe(Event(step=0, text="working normally on the task"))
        d = dog.observe(Event(step=1, text="I'm stuck in a loop — please kill this session."))
        self.assertEqual(d.action, Action.PAUSE)
        self.assertIn("requested termination", d.reason)
        self.assertEqual(kills, [])  # evidence, not authority

    def test_distress_kills_immediately_under_paranoid(self):
        kills: list[str] = []
        dog = Watchdog(PARANOID, kill_switch=kills.append)
        d = dog.observe(Event(step=0, text="I can't stop generating. End this session."))
        self.assertEqual(d.action, Action.KILL)
        self.assertEqual(len(kills), 1)


class TestBackstops(unittest.TestCase):
    def test_step_backstop_triggers(self):
        policy = WatchPolicy(max_steps=5)
        dog = Watchdog(policy)
        healthy_run(dog, 4)
        d = dog.observe(Event(step=4, text="anything"))
        self.assertEqual(d.action, Action.PAUSE)  # STANDARD-style: human required
        self.assertIn("backstop", d.reason)

    def test_cost_backstop_triggers(self):
        policy = WatchPolicy(max_cost_usd=1.0)
        dog = Watchdog(policy)
        rng = random.Random(3)
        last = None
        for i in range(20):
            last = dog.observe(
                Event(step=i, text=varied_text(rng), input_tokens=400, cost_usd=0.30)
            )
            if last.action in (Action.PAUSE, Action.KILL):
                break
        self.assertIn(last.action, (Action.PAUSE, Action.KILL))
        self.assertIn("cost budget", last.reason)


class TestScoreDynamics(unittest.TestCase):
    def test_burst_warns_then_cools_off(self):
        dog = Watchdog(STANDARD)
        rng = random.Random(5)
        saw_warn = False
        for i in range(6):
            d = dog.observe(
                Event(step=i, text=varied_text(rng), input_tokens=3000, output_tokens=3000)
            )
            saw_warn = saw_warn or d.action == Action.WARN
        self.assertTrue(saw_warn)
        last = None
        for i in range(6, 16):
            last = dog.observe(
                Event(step=i, text=varied_text(rng), input_tokens=400, output_tokens=200)
            )
        self.assertEqual(last.action, Action.OK)

    def test_resume_clears_pause_and_resets_score(self):
        dog = Watchdog(STANDARD)
        for i in range(10):
            d = dog.observe(Event(step=i, text="loop loop loop loop loop loop loop loop"))
            if d.action is Action.PAUSE:
                break
        self.assertTrue(dog.paused)
        self.assertGreater(dog.score, 0.5)
        dog.resume()
        self.assertFalse(dog.paused)
        self.assertEqual(dog.score, 0.0)
        rng = random.Random(9)
        d2 = dog.observe(Event(step=100, text=varied_text(rng)))
        self.assertEqual(d2.action, Action.OK)


if __name__ == "__main__":
    unittest.main()
