"""The event model: the governor's only view of a run.

The governor never sees prompts, weights, or provider internals — only a
stream of Events. That constraint is deliberate: a safety layer that needs
model internals to work can't be ported between stacks, and can't be
trusted to survive a refactor of the thing it watches.

Every field here is a *surface* signal — a count, a name, a digest, a path.
Nothing in this module requires interpreting what the model meant. That is
what makes the detectors downstream of it deterministic.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

MODEL_CALL = "model_call"
TOOL_CALL = "tool_call"
NOTE = "note"

_HEX = re.compile(r"\b[0-9a-f]{6,}\b", re.IGNORECASE)
_NUM = re.compile(r"\d+")
_WS = re.compile(r"\s+")


def canonical_args_key(args: Mapping[str, Any] | None) -> str:
    """Stable digest of tool-call arguments.

    Two calls with semantically identical arguments must produce the same
    key regardless of dict ordering — otherwise the loop detector can't
    recognize a retry storm for what it is.
    """
    if not args:
        return ""
    try:
        blob = json.dumps(args, sort_keys=True, default=str)
    except (TypeError, ValueError):
        blob = repr(args)
    return stable_digest(blob)


def stable_digest(blob: str) -> str:
    """Process-independent digest.

    Deliberately *not* :func:`hash` — CPython salts string hashing per
    process, so a fingerprint built on it would compare fine inside one
    run and disagree with the trace of the same run replayed tomorrow. A
    governor whose verdicts aren't reproducible can't be audited.
    """
    return hashlib.blake2b(blob.encode("utf-8", "replace"), digest_size=8).hexdigest()


def error_signature(error: str) -> str:
    """Collapse an error string to its recurring shape.

    Retry storms repeat the *same* failure, but the message rarely repeats
    byte for byte — request ids, timestamps, and retry counters move. Mask
    the volatile parts so "429 rate limited (req a1b2c3)" and
    "429 rate limited (req d4e5f6)" are recognizably one error.
    """
    if not error:
        return ""
    masked = _HEX.sub("#", error.strip().lower())
    masked = _NUM.sub("#", masked)
    return stable_digest(_WS.sub(" ", masked))


@dataclass(frozen=True)
class Event:
    """One observed step of a model run.

    ``kind`` is ``model_call``, ``tool_call``, or ``note``.

    Fields exist to serve a named detector, and none of them require
    reading the model's meaning:

    - ``text`` — repetition, oscillation, distress (surface matching only)
    - ``tool`` / ``args_key`` — tool loops, retry storms, oscillation
    - ``error`` — retry storms (same call *and* same failure)
    - ``input_tokens`` / ``output_tokens`` / ``cost_usd`` — context bloat,
      velocity, and the cost backstop
    - ``artifacts`` — drift. The only deterministic evidence of progress a
      harness can hand us: paths created or modified this step. Absent
      harness support, drift falls back to novel tool targets.
    """

    step: int
    kind: str = MODEL_CALL
    text: str = ""
    tool: str = ""
    args_key: str = ""
    error: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    artifacts: Sequence[str] = ()
    ts: float = field(default_factory=time.time)

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    @property
    def error_key(self) -> str:
        return error_signature(self.error)

    @property
    def target(self) -> str:
        """The (tool, args) pair this step acted on, as one key.

        Progress proxy: a run that keeps producing *new* targets is going
        somewhere, whatever its prose looks like.
        """
        return f"{self.tool}:{self.args_key}" if self.tool else ""
