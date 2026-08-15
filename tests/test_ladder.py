"""Ladder tests: every legal transition, every illegal one, and no flapping.

The transition rules are small enough to test exhaustively over the whole
5x5 matrix, which is the standard this repo holds itself to: if a component
can't be exhausted, it's too complex to be the thing watching everything
else.
"""

from __future__ import annotations

import unittest

from governor import (
    PARANOID,
    STANDARD,
    Action,
    GovernorPolicy,
    IllegalTransition,
    Ladder,
    transition_error,
)

LEVELS = [Action.OK, Action.WARN, Action.THROTTLE, Action.PAUSE, Action.KILL]


class TestTransitionRules(unittest.TestCase):
    def test_every_escalation_is_legal(self):
        for frm in LEVELS:
            for to in LEVELS:
                if frm is Action.KILL or LEVELS.index(to) <= LEVELS.index(frm):
                    continue
                with self.subTest(frm=frm, to=to):
                    self.assertIsNone(transition_error(frm, to))

    def test_staying_put_is_always_legal(self):
        for lvl in LEVELS:
            self.assertIsNone(transition_error(lvl, lvl))

    def test_kill_is_terminal(self):
        for to in LEVELS:
            if to is Action.KILL:
                continue
            with self.subTest(to=to):
                self.assertIsNotNone(transition_error(Action.KILL, to))

    def test_pause_never_falls_on_its_own(self):
        for to in (Action.OK, Action.WARN, Action.THROTTLE):
            with self.subTest(to=to):
                self.assertIn("human resume", transition_error(Action.PAUSE, to) or "")

    def test_de_escalation_is_one_rung_at_a_time(self):
        self.assertIsNone(transition_error(Action.THROTTLE, Action.WARN))
        self.assertIsNotNone(transition_error(Action.THROTTLE, Action.OK))
        self.assertIsNone(transition_error(Action.WARN, Action.OK))

    def test_force_raises_on_illegal_move(self):
        ladder = Ladder(STANDARD, level=Action.THROTTLE)
        with self.assertRaises(IllegalTransition):
            ladder.force(Action.OK)
        self.assertIs(ladder.level, Action.THROTTLE)


class TestHysteresis(unittest.TestCase):
    def test_escalation_is_immediate_and_may_jump_rungs(self):
        ladder = Ladder(STANDARD)
        self.assertIs(ladder.observe(Action.PAUSE), Action.PAUSE)

    def test_warn_needs_the_full_cooldown_to_clear(self):
        policy = GovernorPolicy(name="t", warn_cooldown=3)
        ladder = Ladder(policy)
        ladder.observe(Action.WARN)
        for _ in range(2):
            self.assertIs(ladder.observe(Action.OK), Action.WARN)
        self.assertIs(ladder.observe(Action.OK), Action.OK)

    def test_throttle_descends_through_warn_not_straight_to_ok(self):
        policy = GovernorPolicy(name="t", warn_cooldown=1, throttle_cooldown=1)
        ladder = Ladder(policy)
        ladder.observe(Action.THROTTLE)
        self.assertIs(ladder.observe(Action.OK), Action.WARN)
        self.assertIs(ladder.observe(Action.OK), Action.OK)

    def test_one_unhealthy_observation_restarts_the_cooldown(self):
        policy = GovernorPolicy(name="t", throttle_cooldown=3)
        ladder = Ladder(policy)
        ladder.observe(Action.THROTTLE)
        ladder.observe(Action.OK)
        ladder.observe(Action.OK)
        ladder.observe(Action.THROTTLE)  # signals justify the rung again
        self.assertEqual(ladder.healthy_streak, 0)
        self.assertIs(ladder.observe(Action.OK), Action.THROTTLE)

    def test_alternating_signals_stabilize_instead_of_flapping(self):
        # The flapping scenario: healthy, unhealthy, healthy, unhealthy...
        # Without hysteresis this oscillates WARN/OK forever and fills the
        # trace with noise. With it, the ladder simply holds.
        ladder = Ladder(GovernorPolicy(name="t", warn_cooldown=2))
        levels = [
            ladder.observe(Action.WARN if i % 2 else Action.OK).value for i in range(20)
        ]
        self.assertEqual(set(levels[1:]), {"warn"})

    def test_paused_ladder_ignores_healthy_observations(self):
        ladder = Ladder(STANDARD)
        ladder.observe(Action.PAUSE)
        for _ in range(10):
            self.assertIs(ladder.observe(Action.OK), Action.PAUSE)

    def test_human_resume_lands_on_warn_not_ok(self):
        ladder = Ladder(STANDARD)
        ladder.observe(Action.PAUSE)
        self.assertIs(ladder.human_resume(), Action.WARN)

    def test_resume_is_rejected_when_not_paused(self):
        with self.assertRaises(IllegalTransition):
            Ladder(STANDARD).human_resume()

    def test_paranoid_forgives_more_slowly_than_gentle(self):
        # The presets are a product statement; assert the statement.
        self.assertGreater(PARANOID.warn_cooldown, STANDARD.warn_cooldown)
        self.assertGreater(PARANOID.throttle_cooldown, STANDARD.throttle_cooldown)


if __name__ == "__main__":
    unittest.main()
