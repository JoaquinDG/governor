"""Incident tracing: every decision, with the signals that caused it.

A kill you can't explain afterward is just an outage. The JSONL incident
log records the policy in force, every decision (including the OKs), the
checkpoint captured at each pause, and every human notification — so a
postmortem can replay exactly when the score crossed which threshold and
why, without the process that produced it still being alive.

Schema (one JSON object per line, `schema: "governor.incident.v1"`), and
the shape is deliberately close to Switchboard's and Quorum's traces —
same idea, same discipline: the file is the record, the renderer is
disposable.

| `type`          | when | key fields |
|-----------------|------|------------|
| `session_start` | once, at construction | `session_id`, `policy` (every threshold in force), `detectors` |
| `decision`      | every observation | `step`, `action`, `previous`, `score`, `reason`, `signals[]`, `total_cost_usd`, `throttle?` |
| `checkpoint`    | every PAUSE | `step`, `level`, `score`, `events[]` (the full window the governor read) |
| `notification`  | every human-facing event | `action`, `reason`, `signals[]` |

Each entry in `signals[]` is `{detector, verdict, value, threshold,
severity, message, advisory}` — the tuple that lets someone re-derive the
verdict, or re-tune the threshold, from the file alone. Healthy signals are
sampled in at `GovernorPolicy.trace_healthy_every` so the record shows what
normal looked like, not only the alarms.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator


class IncidentLog:
    """Append-only JSONL incident log.

    Callable, so it drops straight into `Governor(tracer=...)` with no
    adapter. Opens per write rather than holding a handle: a supervisor
    that loses its last records because the process died badly is a
    supervisor that fails exactly when it matters.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def __call__(self, record: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a") as f:
            f.write(json.dumps(record) + "\n")


def read_trace(path: str | Path) -> Iterator[dict]:
    """Stream records back out of a trace file, skipping blank lines."""
    with Path(path).open() as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)
