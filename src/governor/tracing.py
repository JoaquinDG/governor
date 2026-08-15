"""Incident tracing: every decision, with the signals that caused it.

A kill you can't explain afterward is just an outage. The JSONL incident
log records every decision — including the OKs — so postmortems can replay
exactly when the score crossed which threshold and why. It is also the
dataset for tuning detector thresholds against your own workloads.
"""

from __future__ import annotations

import json
from pathlib import Path


class IncidentLog:
    """Append-only JSONL incident log. Callable, so it drops straight into
    `Watchdog(tracer=...)`."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def __call__(self, record: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a") as f:
            f.write(json.dumps(record) + "\n")
