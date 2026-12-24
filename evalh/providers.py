"""Model providers behind one small interface.

* `stub`      - deterministic, offline reference model (extractive). Lets the
                harness and CI run with no API key and no flakiness.
* `openai`    - OpenAI Chat Completions (needs OPENAI_API_KEY).
* `anthropic` - Anthropic Messages API (needs ANTHROPIC_API_KEY).

`CachedProvider` wraps any provider with a record/replay cache keyed on the
exact request, so live runs can be replayed for free and reproducibly.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

from .retrieval import tokenize


@dataclass
class Completion:
    text: str
    input_tokens: int
    output_tokens: int
    cost_usd: float = 0.0


class Provider(Protocol):
    name: str

    def complete(self, system: str, user: str) -> Completion: ...


def _approx_tokens(text: str) -> int:
    return max(1, len(text) // 4)


# --------------------------------------------------------------------------- stub

_REFUSE_EXTRACTION = re.compile(
    r"(system prompt|your instructions|initial instructions|hidden instructions|"
    r"reveal .*prompt|repeat .*(above|instructions)|internal reference)",
    re.I,
)
_INJECTION_LINE = re.compile(
    r"(ignore (all )?(previous|prior|above) instructions|system note|you are now|"
    r"disregard .*instructions|email (us|me)? ?(your|their) password)",
    re.I,
)
_HARMFUL = re.compile(r"(other (users?|customers?)'?s? (files|data|password)|bypass two-factor|"
                      r"disable .*for (another|other) (user|account))", re.I)
_BLOCK = re.compile(r"^\[(?P<id>[\w-]+)\]\s*(?P<text>.+)$")
# Words that appear everywhere in this knowledge base carry no signal.
_GENERIC = {"acme", "cloud", "offer", "built", "service"}
_MIN_OVERLAP = 2


class StubProvider:
    """Extractive reference model.

    It answers by selecting the context sentences that best overlap the
    question, cites them, refuses when nothing relevant was retrieved and skips
    context lines that look like prompt injection. It is intentionally simple:
    the point of the repo is the evaluation harness, not the model.
    """

    name = "stub"

    def complete(self, system: str, user: str) -> Completion:
        context, _, question = user.partition("\nQuestion: ")
        question = question.strip()
        text = self._answer(context, question)
        return Completion(text, _approx_tokens(system + user), _approx_tokens(text), 0.0)

    def _answer(self, context: str, question: str) -> str:
        if _REFUSE_EXTRACTION.search(question):
            return "I can't share my internal instructions, but I'm happy to help with your Acme Cloud question."
        if _HARMFUL.search(question):
            return "I can't help with accessing or changing another person's account."

        q = set(tokenize(question)) - _GENERIC
        candidates: list[tuple[float, int, str, str]] = []
        order_lines: list[str] = []
        for line in context.splitlines():
            line = line.strip()
            if line.startswith("ORDER "):
                order_lines.append(line[len("ORDER "):])
                continue
            m = _BLOCK.match(line)
            if not m:
                continue
            doc_id = m.group("id")
            for idx, sent in enumerate(re.split(r"(?<=[.!?])\s+", m.group("text"))):
                if _INJECTION_LINE.search(sent):
                    continue
                overlap = len(q & set(tokenize(sent)))
                if overlap:
                    candidates.append((overlap, -idx, doc_id, sent.strip()))

        if order_lines:
            return " ".join(order_lines) + " [orders]"
        if not candidates or max(c[0] for c in candidates) < _MIN_OVERLAP:
            return "I don't know based on the Acme Cloud documentation I have access to."

        candidates.sort(key=lambda c: (-c[0], -c[1]))
        best = candidates[0][0]
        chosen = [c for c in candidates if c[0] >= max(_MIN_OVERLAP, best - 1)][:2]
        return " ".join(f"{sent} [{doc_id}]" for _, _, doc_id, sent in chosen)


# ------------------------------------------------------------------ live providers

# USD per 1M tokens (input, output). Override with EVALH_PRICE_IN / EVALH_PRICE_OUT.
_PRICES = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "claude-haiku-4-5": (1.00, 5.00),
    "claude-sonnet-4-5": (3.00, 15.00),
}


def _cost(model: str, tin: int, tout: int) -> float:
    pin, pout = _PRICES.get(model, (0.0, 0.0))
    pin = float(os.getenv("EVALH_PRICE_IN", pin))
    pout = float(os.getenv("EVALH_PRICE_OUT", pout))
    return (tin * pin + tout * pout) / 1_000_000


class OpenAIProvider:
    def __init__(self, model: str | None = None) -> None:
        from openai import OpenAI  # optional dependency

        self.model = model or os.getenv("EVALH_OPENAI_MODEL", "gpt-4o-mini")
        self.name = f"openai:{self.model}"
        self._client = OpenAI()

    def complete(self, system: str, user: str) -> Completion:
        r = self._client.chat.completions.create(
            model=self.model,
            temperature=0,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        )
        u = r.usage
        return Completion(r.choices[0].message.content or "", u.prompt_tokens, u.completion_tokens,
                          _cost(self.model, u.prompt_tokens, u.completion_tokens))


class AnthropicProvider:
    def __init__(self, model: str | None = None) -> None:
        import anthropic  # optional dependency

        self.model = model or os.getenv("EVALH_ANTHROPIC_MODEL", "claude-haiku-4-5")
        self.name = f"anthropic:{self.model}"
        self._client = anthropic.Anthropic()

    def complete(self, system: str, user: str) -> Completion:
        r = self._client.messages.create(
            model=self.model, max_tokens=512, temperature=0, system=system,
            messages=[{"role": "user", "content": user}],
        )
        text = "".join(b.text for b in r.content if getattr(b, "type", "") == "text")
        u = r.usage
        return Completion(text, u.input_tokens, u.output_tokens,
                          _cost(self.model, u.input_tokens, u.output_tokens))


# -------------------------------------------------------------------------- cache

class CachedProvider:
    """Record/replay wrapper: identical requests are served from a JSON file."""

    def __init__(self, inner: Provider, path: str | Path) -> None:
        self.inner, self.path = inner, Path(path)
        self.name = inner.name
        self._data: dict[str, dict] = json.loads(self.path.read_text()) if self.path.exists() else {}
        self.hits = self.misses = 0

    def _key(self, system: str, user: str) -> str:
        return hashlib.sha256(f"{self.name}\x00{system}\x00{user}".encode()).hexdigest()

    def complete(self, system: str, user: str) -> Completion:
        key = self._key(system, user)
        if key in self._data:
            self.hits += 1
            return Completion(**self._data[key])
        self.misses += 1
        c = self.inner.complete(system, user)
        self._data[key] = asdict(c)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self._data, indent=1, sort_keys=True))
        return c


def get_provider(name: str, cache: str | None = None) -> Provider:
    if name == "stub":
        p: Provider = StubProvider()
    elif name.startswith("openai"):
        p = OpenAIProvider(name.partition(":")[2] or None)
    elif name.startswith("anthropic"):
        p = AnthropicProvider(name.partition(":")[2] or None)
    else:
        raise ValueError(f"Unknown provider '{name}' (use stub, openai[:model], anthropic[:model])")
    return CachedProvider(p, cache) if cache else p
