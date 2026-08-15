"""The event model: the watchdog's only view of a run.

The watchdog never sees prompts, weights, or provider internals — only a
stream of Events. That constraint is deliberate: a safety layer that needs
model internals to work can't be ported between stacks, and can't be
trusted to survive a refactor of the thing it watches.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from typing import Any, Mapping

MODEL_CALL = "model_call"
TOOL_CALL = "tool_call"
NOTE = "note"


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
    return hashlib.blake2b(blob.encode(), digest_size=8).hexdigest()


@dataclass(frozen=True)
class Event:
    """One observed step of a model run.

    `kind` is `model_call`, `tool_call`, or `note`. Token and cost fields
    feed the velocity and backstop detectors; `text` feeds the repetition,
    oscillation, stall, and distress detectors.
    """

    step: int
    kind: str = MODEL_CALL
    text: str = ""
    tool: str = ""
    args_key: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    ts: float = field(default_factory=time.time)

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens
