"""Wrapper and replay tests.

Two claims get checked here. First, that `Supervised` really is duck-typed:
it must work against an object it has never heard of and degrade politely
when that object's result looks unfamiliar. Second, that an incident is
reconstructable from the trace file alone — the renderer is handed nothing
but a path.
"""

from __future__ import annotations

import io
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import dataclass, field
from pathlib import Path

from governor import (
    STANDARD,
    Action,
    Governor,
    GovernorHalt,
    GovernorPaused,
    GovernorPolicy,
    GovernorStop,
    IncidentLog,
    Supervised,
    extract_outcomes,
)
from governor.replay import render


@dataclass
class FakeAttempt:
    output_text: str
    input_tokens: int = 500
    output_tokens: int = 200
    total_cost_usd: float = 0.01
    error: str = ""


@dataclass
class FakeResult:
    final_text: str = ""
    attempts: list = field(default_factory=list)
    total_cost_usd: float = 0.0


class LoopingBroker:
    """Returns the same answer forever, in Switchboard's result shape."""

    def __init__(self, text: str = "the same answer, unchanged") -> None:
        self.text = text
        self.calls = 0

    def run(self, task):
        self.calls += 1
        return FakeResult(final_text=self.text, attempts=[FakeAttempt(self.text)])


class PlainBroker:
    """No `attempts` — just text on the result, like most simpler clients."""

    def run(self, task):
        return FakeResult(final_text=f"answer for {task}")


class TestExtractor(unittest.TestCase):
    def test_reads_attempts_when_present(self):
        result = FakeResult(attempts=[FakeAttempt("a"), FakeAttempt("b", error="503")])
        outcomes = extract_outcomes(result)
        self.assertEqual(len(outcomes), 2)
        self.assertEqual(outcomes[1].error, "503")

    def test_falls_back_to_result_text(self):
        self.assertEqual(extract_outcomes(FakeResult(final_text="hi"))[0].text, "hi")

    def test_never_raises_on_an_unfamiliar_result(self):
        # A supervisor that dies on an unexpected shape has failed at its
        # one job — the wrapped system is allowed to change.
        outcomes = extract_outcomes(object())
        self.assertEqual(len(outcomes), 1)


class TestSupervised(unittest.TestCase):
    def test_rejects_objects_without_run(self):
        with self.assertRaises(TypeError):
            Supervised(object(), Governor(STANDARD))

    def test_passes_healthy_calls_straight_through(self):
        broker = PlainBroker()
        sup = Supervised(broker, Governor(STANDARD))
        for i in range(5):
            self.assertIn("answer for", sup.run(f"task-{'ab' * (i + 1)}").final_text)

    def test_stops_the_caller_when_the_ladder_pauses(self):
        sup = Supervised(LoopingBroker(), Governor(STANDARD))
        with self.assertRaises(GovernorPaused) as caught:
            for _ in range(20):
                sup.run("same task")
        self.assertIn("repetition", [s.detector for s in caught.exception.decision.tripped])

    def test_stop_at_lets_a_caller_bail_out_early(self):
        # Lowering stop_at changes this caller's tolerance, not the ladder.
        policy = GovernorPolicy(name="t", warn_at=0.2, throttle_at=0.3, pause_at=0.99, kill_at=1.1)
        sup = Supervised(
            LoopingBroker(), Governor(policy, sleep=lambda s: None), stop_at=Action.THROTTLE
        )
        with self.assertRaises(GovernorStop) as caught:
            for _ in range(20):
                sup.run("same task")
        self.assertIs(caught.exception.decision.action, Action.THROTTLE)
        self.assertNotIsInstance(caught.exception, GovernorPaused)

    def test_a_paused_governor_refuses_further_calls(self):
        broker = LoopingBroker()
        sup = Supervised(broker, Governor(STANDARD))
        with self.assertRaises(GovernorPaused):
            for _ in range(20):
                sup.run("same task")
        calls_at_pause = broker.calls
        with self.assertRaises(GovernorPaused):
            sup.run("same task")
        self.assertEqual(broker.calls, calls_at_pause, "the wrapped call must not run")

    def test_a_killed_governor_refuses_further_calls(self):
        gov = Governor(STANDARD, kill_switch=lambda r: None)
        sup = Supervised(LoopingBroker(), gov)
        gov.terminate("operator")
        with self.assertRaises(GovernorHalt):
            sup.run("anything")


class TestReplayFromTraceAlone(unittest.TestCase):
    def _trace(self, path: Path) -> None:
        gov = Governor(STANDARD, tracer=IncidentLog(path), session_id="replay-test")
        sup = Supervised(LoopingBroker(), gov)
        try:
            for _ in range(20):
                sup.run("same task")
        except GovernorPaused:
            pass
        gov.terminate("operator confirmed")

    def test_renders_a_timeline_with_signals_and_thresholds(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "incident.jsonl"
            self._trace(path)
            buf = io.StringIO()
            with redirect_stdout(buf):
                code = render(path)
        out = buf.getvalue()
        self.assertEqual(code, 0)
        self.assertIn("replay-test", out)
        self.assertIn("pause", out)
        self.assertIn("kill", out)
        self.assertIn("repetition", out)
        self.assertIn("threshold=", out)
        self.assertIn("checkpoint at step", out)
        self.assertIn("notified human", out)

    def test_reports_the_policy_that_was_in_force(self):
        # Thresholds move over a project's life; an incident read months
        # later has to be judged against the ones that actually applied.
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "incident.jsonl"
            self._trace(path)
            buf = io.StringIO()
            with redirect_stdout(buf):
                render(path)
        self.assertIn(f"pause {STANDARD.pause_at}", buf.getvalue())

    def test_empty_trace_is_reported_not_crashed(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "empty.jsonl"
            path.write_text("")
            buf = io.StringIO()
            with redirect_stdout(buf):
                self.assertEqual(render(path), 1)


if __name__ == "__main__":
    unittest.main()
