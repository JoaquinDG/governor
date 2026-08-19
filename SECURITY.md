# Security Policy

Governor is a supervision layer you run yourself around your own agent loop.
There is no Governor service and no hosted endpoint. It is a safety control,
which means the vulnerabilities that matter are the ones that stop it being
one: a detector that can be walked past, a ladder that will not climb, or a
kill switch that does not fire.

A safety layer that fails quietly is worse than no safety layer, because
something is relying on it.

## Reporting

Use GitHub's private vulnerability reporting:
**[Report a vulnerability](https://github.com/JoaquinDG/governor/security/advisories/new)**.
That opens a thread visible only to you and me.

If that is not available to you, email **joaquin.diaz@newryglobal.com** with
`[governor security]` in the subject line.

Please do not open a public issue for something you believe is exploitable.
For everything else a public issue is the right venue and is genuinely
welcome.

## What to expect

One maintainer, no security team, no bug bounty. What I can commit to:

- **Acknowledgement within 72 hours.** If you have not heard back by then,
  assume the message went astray and chase it.
- An assessment, with reasoning, within two weeks.
- Credit in the advisory and in the changelog, unless you would rather not
  be named.

I would much rather hear about something that turns out to be nothing than
not hear about it.

## In scope

- **Detector evasion.** A sequence that is genuinely a runaway (repeated
  text, repeated calls, repeated errors, growing prompts, no progress) but
  stays below every detector. Construct one and it is a finding, whether or
  not you think it is realistic.
- **Ladder failures.** Any path by which a detected condition does not
  produce the rung it should, including using hysteresis to oscillate under
  a threshold indefinitely and never escalate.
- **Fail-open behaviour.** The governor erroring, timing out, or being
  starved of events, and the supervised loop continuing as if it had been
  cleared.
- **Kill switch failures.** `terminate()` returning without the work
  actually stopping, or a path by which a supervised agent outlives it.
- **Escapes from the supervised path.** An agent reaching tools, sockets or
  the filesystem without the monitor seeing the step. The live demo really
  reads and writes files and really opens sockets, so this is not
  hypothetical.
- **Sensitive payloads in incident traces.** Traces are meant to be
  replayable evidence, not a copy of everything the agent touched.
- **Determinism failures.** Replay reconstructing an incident differently
  from the run that produced it. The evidence has to be trustworthy for any
  of this to mean anything.

## Out of scope

- **False positives on healthy work.** Governor pausing a run it should have
  left alone is a real bug and a serious one, but it belongs in a public
  issue with the trace attached, not in a private advisory. The threshold
  sweep exists to reason about exactly this tradeoff.
- Models producing wrong, biased or unpleasant answers.
- Vulnerabilities in the model providers or in the tools your agent calls.
- Anything that already assumes the attacker holds your API keys or has
  write access to your machine.

## Supported versions

`main` and the most recent release. There are no backports to older tags.
