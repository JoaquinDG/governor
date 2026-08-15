"""Governor: a behavioral watchdog and kill switch for runaway LLM agents.

Zero dependencies. Feed it events; it tells you when to warn, throttle,
pause, or kill — and why.
"""

from .actions import RANK, Action
from .adapters import StepOutcome, GovernorHalt, GovernorPaused, run_guarded
from .detectors import (
    DISTRESS_PHRASES,
    ContextBloatDetector,
    Detector,
    DistressDetector,
    OscillationDetector,
    RepetitionDetector,
    Signal,
    StallDetector,
    ToolLoopDetector,
    VelocityDetector,
    default_detectors,
)
from .events import MODEL_CALL, NOTE, TOOL_CALL, Event, canonical_args_key
from .monitor import Decision, Watchdog
from .policy import GENTLE, PARANOID, STANDARD, WatchPolicy
from .tracing import IncidentLog

__version__ = "0.1.0"

__all__ = [
    "Action",
    "RANK",
    "ContextBloatDetector",
    "Decision",
    "Detector",
    "DistressDetector",
    "DISTRESS_PHRASES",
    "Event",
    "GENTLE",
    "IncidentLog",
    "MODEL_CALL",
    "NOTE",
    "OscillationDetector",
    "PARANOID",
    "RepetitionDetector",
    "Signal",
    "STANDARD",
    "StallDetector",
    "StepOutcome",
    "TOOL_CALL",
    "ToolLoopDetector",
    "GovernorHalt",
    "GovernorPaused",
    "VelocityDetector",
    "WatchPolicy",
    "Watchdog",
    "canonical_args_key",
    "default_detectors",
    "run_guarded",
]
