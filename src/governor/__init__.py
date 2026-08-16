"""Governor: a runaway-session governor for LLM agent loops.

Like the mechanical governor on a steam engine: dumb, deterministic, and
speed-capping, with no understanding of the engine required. Feed it one
event per step; it tells you when to warn, throttle, pause, or kill, and
which signal said so.

Zero dependencies. Runs fully offline.
"""

from .actions import RANK, Action
from .adapters import (
    GovernorHalt,
    GovernorPaused,
    GovernorStop,
    StepOutcome,
    run_guarded,
)
from .detectors import (
    DISTRESS_PHRASES,
    ContextBloatDetector,
    Detector,
    DistressDetector,
    DriftDetector,
    EmptyOutputDetector,
    OscillationDetector,
    RepetitionDetector,
    RetryStormDetector,
    Signal,
    ToolLoopDetector,
    VelocityDetector,
    default_detectors,
    progress_evidence,
)
from .events import (
    MODEL_CALL,
    NOTE,
    TOOL_CALL,
    Event,
    canonical_args_key,
    error_signature,
    stable_digest,
)
from .ladder import IllegalTransition, Ladder, transition_error
from .monitor import TRACE_SCHEMA, Checkpoint, Decision, Governor
from .policy import (
    GENTLE,
    PARANOID,
    STANDARD,
    DetectorThresholds,
    GovernorPolicy,
)
from .supervised import Supervised, extract_outcomes
from .throttle import Throttle, ThrottleEffect
from .tracing import IncidentLog, read_trace

__version__ = "0.4.1"

__all__ = [
    "Action",
    "Checkpoint",
    "ContextBloatDetector",
    "DISTRESS_PHRASES",
    "Decision",
    "Detector",
    "DetectorThresholds",
    "DistressDetector",
    "DriftDetector",
    "EmptyOutputDetector",
    "Event",
    "GENTLE",
    "Governor",
    "GovernorHalt",
    "GovernorPaused",
    "GovernorPolicy",
    "GovernorStop",
    "IllegalTransition",
    "IncidentLog",
    "Ladder",
    "MODEL_CALL",
    "NOTE",
    "OscillationDetector",
    "PARANOID",
    "RANK",
    "RepetitionDetector",
    "RetryStormDetector",
    "STANDARD",
    "Signal",
    "StepOutcome",
    "Supervised",
    "TOOL_CALL",
    "TRACE_SCHEMA",
    "Throttle",
    "ThrottleEffect",
    "ToolLoopDetector",
    "VelocityDetector",
    "canonical_args_key",
    "default_detectors",
    "error_signature",
    "extract_outcomes",
    "progress_evidence",
    "read_trace",
    "run_guarded",
    "stable_digest",
    "transition_error",
]
