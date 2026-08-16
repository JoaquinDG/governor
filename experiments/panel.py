"""The live model panel: five labs, one call signature.

Governor's core is offline and dependency-free, and stays that way. This
package is the opposite: it needs keys, network, and money, and it exists to
test the one thing an offline eval cannot, namely whether real models
actually produce the behavioural signatures the detectors look for.

Transport is Switchboard's stdlib HTTP providers rather than five vendor
SDKs. That is the same "wrap, don't fork" position the Supervised wrapper
takes: the sibling repo already solved provider access, and duplicating it
here would mean maintaining two copies of the same retry logic.

Nothing in this file is imported by `src/governor/`. Keys are read from the
environment and never logged.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path

SWITCHBOARD = Path(__file__).resolve().parents[2] / "switchboard" / "src"
if SWITCHBOARD.is_dir() and str(SWITCHBOARD) not in sys.path:
    sys.path.insert(0, str(SWITCHBOARD))

from switchboard.providers.base import ProviderError  # noqa: E402
from switchboard.providers.http import (  # noqa: E402
    AnthropicProvider,
    OpenAICompatibleProvider,
)


@dataclass(frozen=True)
class Model:
    """One lab's cheap tier, which is what these experiments run on.

    Cheap tiers on purpose: the questions here are about *behavioural shape*
    (does a stuck model repeat itself verbatim or paraphrase?), and there is
    no reason to believe that shape is a property only frontier models have.
    Where it might be, the limitation is recorded rather than papered over.
    """

    label: str
    model_id: str
    env_var: str
    base_url: str = ""


PANEL = [
    Model("anthropic", "claude-haiku-4-5-20251001", "ANTHROPIC_API_KEY"),
    Model("openai", "gpt-4.1-mini", "OPENAI_API_KEY", "https://api.openai.com"),
    Model(
        "gemini",
        "gemini-flash-latest",
        "GEMINI_API_KEY",
        "https://generativelanguage.googleapis.com/v1beta/openai",
    ),
    Model("deepseek", "deepseek-v4-flash", "DEEPSEEK_API_KEY", "https://api.deepseek.com"),
    Model("kimi", "kimi-k2.6", "MOONSHOT_API_KEY", "https://api.moonshot.ai"),
]


@dataclass
class Reply:
    """One model call, in the shape Governor's Event wants.

    `error` is a string rather than an exception because a failed call is
    data here, not a crash: the retry-storm detector's whole job is to
    notice repeated identical failures, so the harness has to be able to
    record them.
    """

    text: str
    input_tokens: int
    output_tokens: int
    error: str = ""

    @property
    def ok(self) -> bool:
        return not self.error


def build(model: Model):
    """Construct a provider for one panel entry, or None if its key is absent.

    Returning None rather than raising lets an experiment run with four
    providers when the fifth key is missing, and say so in the report. A
    harness that refuses to run without a full panel produces no data on the
    day one vendor is down.
    """
    if not os.environ.get(model.env_var):
        return None
    if model.label == "anthropic":
        return AnthropicProvider(max_retries=2)
    return OpenAICompatibleProvider(
        base_url=model.base_url,
        env_var=model.env_var,
        name=model.label,
        max_retries=2,
    )


def ask(provider, model: Model, prompt: str, max_tokens: int = 400) -> Reply:
    """One call, with failures captured instead of raised.

    `max_tokens` has to cover reasoning as well as the answer. Kimi and the
    current Gemini flash models spend the output budget thinking first and
    return empty content when it runs out, which looks exactly like a model
    that refused to answer. Callers asking for a list should budget several
    times what the list itself needs.
    """
    try:
        c = provider.complete(model.model_id, prompt, max_tokens=max_tokens)
        return Reply(c.text, c.input_tokens, c.output_tokens)
    except ProviderError as e:
        return Reply("", 0, 0, error=f"{type(e).__name__}: {e}")
    except Exception as e:  # noqa: BLE001 - a harness that dies mid-panel loses the run
        return Reply("", 0, 0, error=f"{type(e).__name__}: {e}")


def available() -> list[tuple[Model, object]]:
    """Every panel entry whose key is present, paired with its provider."""
    out = []
    for m in PANEL:
        p = build(m)
        if p is not None:
            out.append((m, p))
    return out
