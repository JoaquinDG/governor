# Governor

**A behavioral watchdog and kill switch for runaway LLM agents.**

Zero dependencies. Runs fully offline out of the box. `git clone`, run the tests, watch a simulated agent get caught in under a minute.

```bash
PYTHONPATH=src python3 -m unittest discover -s tests   # 31 tests
PYTHONPATH=src python3 evals/runaway_eval.py           # 6 runaway scenarios
PYTHONPATH=src python3 examples/quickstart.py          # full demo, no API keys
```

## The problem

Every team running agentic LLM loops eventually lives the same scene: the session degenerates into a loop, the meter runs, and the only kill switch is a human staring at a screen — minutes slow, while the loop burns budget in seconds. Sometimes the model even *tells* you ("I'm stuck in a loop, please kill this session") and you still spend ten minutes finding the right process to kill.

The standard mitigations are static limits — `max_tokens`, timeouts, `max_iterations` — and they are both **too loose** (a pathological loop that stays under budget per iteration runs forever) and **too tight** (a healthy 200-step deep-research run gets beheaded at step 50). The limit that matters isn't how long the run is; it's whether the run is *going anywhere*.

And "the loop" is not one failure. In practice it shows up as at least six:

| Failure mode | Shape |
|---|---|
| Copy-paste repeater | near-identical output every turn, counter included |
| Tool ping-pong | A → B → A → B, each step locally sensible, globally nowhere |
| Retry storm | same tool, same args, hoping for a different answer |
| Context-bloat spiral | prompt doubles every turn; cost quadratic, progress flat |
| Slow-burn drift | technically novel tokens, zero new information |
| Distress call | the model itself asks to be stopped — routed to the slowest channel available: your attention |

## The approach

Governor sits *next to* your agent loop, not inside it. You report one `Event` per step (model call or tool call); the watchdog answers with one of five actions:

```
OK → WARN → THROTTLE → PAUSE → KILL
```

Five design commitments:

1. **The watchdog is dumber than the watched.** All detectors are deterministic, stdlib-only, and explainable. No LLM in the safety path: a watchdog that can itself loop, hallucinate, or run out of quota is decoration, not protection. (Hardware watchdog timers work the same way.)
2. **A ladder, not a switch.** Killing destroys state, and most loops are recoverable if caught early. WARN logs, THROTTLE is a hook (sleep, downgrade the model, truncate context — your call), PAUSE suspends for a human, KILL terminates. A watchdog whose only move is termination gets disabled by the first team it false-positives on.
3. **Distress is evidence, not authority.** When a model asks to be killed, that's a strong signal — routed to a human by default. The watched system doesn't get to order its own execution, and it doesn't get to cry wolf into an automatic kill.
4. **Static limits are backstops, not the defense.** Step/cost/wall-clock budgets still exist, as the floor that catches everything the behavioral detectors miss — including detector bugs.
5. **Every decision is auditable.** Each action is traced to JSONL with the signals that caused it. A kill you can't explain afterward is just an outage; the trace is also the dataset for tuning thresholds against your own workloads.

## Architecture

```mermaid
flowchart LR
    A[Your agent loop] -->|one Event per step:<br/>text · tool · args · tokens · cost| W{Watchdog}
    W --> D1[Repetition<br/>near-dup streak]
    W --> D2[Tool loop<br/>same call, same args]
    W --> D3[Oscillation<br/>period 2-3 cycles]
    W --> D4[Context bloat<br/>geometric prompt growth]
    W --> D5[Velocity<br/>token burn rate]
    W --> D6[Stall<br/>novel tokens, no progress]
    W --> D7[Distress<br/>model asks to stop]
    D1 & D2 & D3 & D4 & D5 & D6 & D7 -->|weighted signals,<br/>top-2 combine, score decays| S[Risk score]
    S --> L{Ladder<br/>warn / throttle / pause / kill}
    B[Static backstops<br/>steps · cost · wall time] -.->|bypass score| L
    D7 -.->|bypass score| L
    L -->|PAUSE + KILL recommendation| H[Human:<br/>terminate or resume]
    L -->|KILL, if authorized| K[Kill switch<br/>your callback]
    W -.-> TR[(JSONL incident log)]
```

Scoring details:

- Each detector testifies with a severity (0.0–1.0) and a message; detectors never act.
- Weighted signals combine as `top + 0.5 × second` — independent failures compound, correlated echoes of the same failure don't run away.
- The score decays each step, so a transient burst cools off instead of haunting the run.
- KILL requires *sustained* criticality (`kill_after_consecutive` steps at/above the kill threshold). Distress calls and backstop breaches bypass the score entirely.

## Policies

"How jumpy should the kill switch be?" is a product decision, so it lives in one named, auditable object:

| | `GENTLE` | `STANDARD` | `PARANOID` |
|---|---|---|---|
| Use case | interactive, human at keyboard | default | unattended production |
| kill threshold | 0.95 (×3 sustained) | 0.90 (×2 sustained) | 0.75 (×1) |
| human must confirm kill | yes | yes | **no** |
| backstops | 500 steps / $5 / 30 min | same | 300 steps / $2 / 30 min |

The reasoning behind `PARANOID`'s auto-kill: in an unattended run, PAUSE is just a slow KILL — the run is dead either way, so waiting for a human who isn't there only extends the billing. Flip `require_human_for_kill` knowingly.

## Wiring into a real agent loop

Two integration styles. Wrap your whole step loop:

```python
from governor import STANDARD, StepOutcome, GovernorPaused, GovernorHalt, Watchdog, run_guarded

dog = Watchdog(STANDARD, kill_switch=lambda reason: session.close())

def step(i: int) -> StepOutcome:
    resp = my_agent.step()           # your existing loop body
    return StepOutcome(
        text=resp.text, tool=resp.tool_name, args=resp.tool_args,
        input_tokens=resp.usage.input, output_tokens=resp.usage.output,
        cost_usd=resp.cost,
    )

try:
    run_guarded(dog, step)
except GovernorPaused as e:
    ...  # alert a human; later: dog.resume() or dog.terminate()
except GovernorHalt as e:
    ...  # watchdog executed the kill switch; read e.decision.reason
```

…or report events manually next to your existing calls (easiest retrofit):

```python
decision = watchdog.observe(Event(step=i, text=resp.text, input_tokens=...))
if decision.action is Action.PAUSE:
    break  # and page a human
```

The kill switch is an injected callable on purpose: Governor never owns your session. Closing streams, cancelling tasks, revoking keys — that stays in your code, invoked with a reason.

## Design decisions & tradeoffs

**Shingles and digests, not embeddings.** Near-duplicate detection uses word-shingle Jaccard similarity; cycle detection uses exact digests. An embedding model would catch more paraphrase-level loops, but it adds a model (with its own failure modes and bill) to the safety path, and it's a black box when you need to explain a kill. The stall detector covers the "novel wording, no progress" gap at low weight.

**Digit masking.** Real loops almost always embed a counter, attempt number, ID, or timestamp — the text changes every turn while meaning nothing new. Both fingerprints mask digit runs (`attempt 47` → `attempt #`), which the eval suite proved necessary: without it, the counter-disguised repeater sailed past the similarity threshold.

**One-state cycles are not oscillation.** A constant output matches every periodic pattern mathematically. Oscillation requires ≥ 2 distinct states in the cycle; the single-state case is repetition's jurisdiction. Otherwise both detectors testify to the same failure and the score double-counts it.

**Resume resets the score.** When a human reviews a pause and chooses to continue, the accumulated risk score clears — from that point the human *is* the containment layer until fresh signals rebuild it. If you want the watchdog to stay jumpy after resume, don't call `resume()`; start a new supervised segment instead.

**Throttling is a hook, not a behavior.** What "slow down" means is application-specific (sleep, downgrade to a cheaper model, truncate context, shed tool calls). Governor surfaces the THROTTLE decision and leaves the mechanism to you — a wrong generic throttle is worse than none.

**Kill authority defaults to the human.** `require_human_for_kill=True` means the watchdog *recommends*; the human executes via `terminate()`. This costs minutes in unattended settings and saves you from the false-positive that kills a healthy overnight batch. Choose per deployment.

## What the test suite caught (learnings)

1. **Counter-disguised loops evaded repetition detection.** `attempt 3: <body>` vs `attempt 4: <body>` dropped shingle similarity to ~0.64 — under the 0.85 threshold. Fix: digit masking in normalization, now covered by a regression test.
2. **Oscillation fired on constant output.** `AAAA` satisfies a period-2 pattern, double-counting repetition's case and inflating the score. Fix: require ≥ 2 distinct states per cycle.
3. **The masking fix broke the healthy-run fixtures.** The test vocabulary was `w0..w299` — all digits, so masking collapsed every "varied" text into the same string and the healthy-run guard tripped PAUSE. The *test data* was the bug; the vocab is now letter-based. Meta-lesson: after touching normalization, re-run the false-positive guards first — they're the fastest way to learn what your normalization actually erases.

The broader lesson, same as always: scenario evals that encode *product expectations* ("a 150-step healthy run finishes untouched", "a burst is warned, then forgiven") catch a different class of bug than unit tests. Both are in CI.

## Repo map

```
src/governor/
  events.py       Event: the watchdog's only view of a run
  detectors.py    7 deterministic detectors + Signal
  policy.py       WatchPolicy + GENTLE / STANDARD / PARANOID presets
  actions.py      the response ladder (OK -> WARN -> THROTTLE -> PAUSE -> KILL)
  monitor.py      Watchdog: scoring, ladder, human authority, backstops
  adapters.py     run_guarded loop wrapper + GovernorPaused / GovernorHalt
  tracing.py      JSONL incident log
tests/            31 unit tests (detectors, scoring, ladder, backstops, human controls)
evals/            6 runaway scenarios incl. 2 false-positive guards
examples/         offline quickstart: simulated agent degenerates, gets caught
```

## Roadmap

- Sliding-window trend detector (score velocity, not just level) for loops that escalate slowly enough to stay under every per-step threshold
- Per-detector suppressions with justification (e.g., allowlist a polling tool that legitimately repeats identical calls)
- Trace-driven threshold tuning: replay incident logs, sweep thresholds, report catch-time vs false-positive tradeoff curves
- Framework adapters (LangGraph, Claude Agent SDK, OpenAI Agents) as drop-in middleware

## Changelog

**0.1.0**
- Initial release: 7 detectors, 5-rung response ladder, 3 policy presets, human-in-the-loop kill authority, JSONL incident tracing, scenario eval suite

MIT licensed.
